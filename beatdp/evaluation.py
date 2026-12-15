"""Shared evaluation protocol for the PAC experiments.

- 5 x 5 repeated stratified CV at record level, out-of-fold (OOF) scores.
- Identical LightGBM hyperparameters for every feature set (no tuning).
- Metrics: AUPRC, AUROC, sensitivity at fixed specificity, mean over repeats
  of pooled OOF scores.
- Uncertainty: stratified bootstrap over records (class ratio fixed),
  averaging over CV repeats; paired for differences.
- Secondary test: Nadeau-Bengio corrected repeated-CV t-test.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold

CLASSES = ["NORM", "AF", "IAVB", "LBBB", "RBBB", "PAC", "VEB", "STD", "STE"]
PAC = CLASSES.index("PAC")

N_SPLITS, N_REPEATS, SEED = 5, 5, 42
N_BOOT = 2000

LGBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    n_jobs=1,
)


def make_splits(y: np.ndarray, seed: int = SEED):
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def _fit_fold(Xtr, ytr, Xte, seed):
    model = LGBMClassifier(random_state=seed, **LGBM_PARAMS)
    model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1], model.booster_.feature_importance("gain")


def run_cv(get_xy: Callable, y: np.ndarray, names: list[str], splits, n_jobs: int = -1):
    """get_xy(name, fold, train_idx, test_idx) -> (X_train, X_test).

    Returns OOF scores {name: (n_repeats, n_records)}, per-fold metrics and
    mean gain importance per arm."""
    jobs = [(name, f, tr, te) for name in names for f, (tr, te) in enumerate(splits)]
    data = [get_xy(name, f, tr, te) for name, f, tr, te in jobs]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(Xtr, y[tr], Xte, SEED + f)
        for (name, f, tr, te), (Xtr, Xte) in zip(jobs, data)
    )
    oof = {name: np.full((N_REPEATS, len(y)), np.nan) for name in names}
    importance = {}
    rows = []
    for (name, f, tr, te), (score, imp) in zip(jobs, results):
        oof[name][f // N_SPLITS, te] = score
        importance[name] = importance.get(name, 0) + imp / len(splits)
        rows.append({
            "feature_set": name, "repeat": f // N_SPLITS, "fold": f % N_SPLITS,
            "n_train": len(tr), "n_test": len(te),
            "auprc": average_precision_score(y[te], score),
            "auroc": roc_auc_score(y[te], score),
        })
    return oof, pd.DataFrame(rows), importance


def frame_getter(feats: pd.DataFrame, sets: dict[str, list[str]]):
    def get_xy(name, f, tr, te):
        cols = sets[name]
        return feats.loc[tr, cols].to_numpy(), feats.loc[te, cols].to_numpy()
    return get_xy


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def sens_at_spec(y, score, spec):
    fpr, tpr, _ = roc_curve(y, score)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def pooled_metrics(y, oof_set):
    m = {"auprc": [], "auroc": [], "sens@spec0.90": [], "sens@spec0.95": []}
    for s in oof_set:
        m["auprc"].append(average_precision_score(y, s))
        m["auroc"].append(roc_auc_score(y, s))
        m["sens@spec0.90"].append(sens_at_spec(y, s, 0.90))
        m["sens@spec0.95"].append(sens_at_spec(y, s, 0.95))
    return {k: float(np.mean(v)) for k, v in m.items()}


def _boot_chunk(y, oof_a, oof_b, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = {"auprc": [], "auroc": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yb = y[idx]
        for metric, fn in (("auprc", average_precision_score), ("auroc", roc_auc_score)):
            va = np.mean([fn(yb, s[idx]) for s in oof_a])
            vb = np.mean([fn(yb, s[idx]) for s in oof_b]) if oof_b is not None else 0.0
            out[metric].append(va - vb)
    return out


def bootstrap(y, oof_a, oof_b=None, n_boot=N_BOOT, seed=SEED, n_jobs=-1, chunks=10):
    """Bootstrap distribution of AUPRC/AUROC of arm a, or of the paired
    difference a - b, averaged over CV repeats."""
    per = int(np.ceil(n_boot / chunks))
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_boot_chunk)(y, oof_a, oof_b, per, seed + 1000 * c) for c in range(chunks)
    )
    return {k: np.concatenate([p[k] for p in parts])[:n_boot] for k in ("auprc", "auroc")}


def ci(dist):
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return float(lo), float(hi)


def corrected_t_test(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test, repeated k-fold form."""
    diffs = np.asarray(diffs)
    n = len(diffs)
    var = diffs.var(ddof=1)
    if var == 0:
        return float("nan"), float("nan")
    t = diffs.mean() / np.sqrt((1 / n + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=n - 1))


def summarize_arms(y, oof, sets_sizes: dict, roles: dict):
    rows = []
    for name in oof:
        m = pooled_metrics(y, oof[name])
        boot = bootstrap(y, oof[name])
        rows.append({
            "feature_set": name, "role": roles.get(name, "exploratory"),
            "n_features": sets_sizes.get(name),
            "auprc": m["auprc"], "auprc_lo": ci(boot["auprc"])[0], "auprc_hi": ci(boot["auprc"])[1],
            "auroc": m["auroc"], "auroc_lo": ci(boot["auroc"])[0], "auroc_hi": ci(boot["auroc"])[1],
            "sens@spec0.90": m["sens@spec0.90"], "sens@spec0.95": m["sens@spec0.95"],
        })
    return pd.DataFrame(rows)


def compare_arms(y, oof, folds, comparisons):
    """comparisons: list of (a, b, role). Paired bootstrap + corrected t-test."""
    n_train, n_test = int(folds["n_train"].mean()), int(folds["n_test"].mean())
    rows = []
    for a, b, role in comparisons:
        boot = bootstrap(y, oof[a], oof[b])
        fa = folds[folds.feature_set == a].sort_values(["repeat", "fold"])["auprc"].to_numpy()
        fb = folds[folds.feature_set == b].sort_values(["repeat", "fold"])["auprc"].to_numpy()
        t, p = corrected_t_test(fa - fb, n_train, n_test)
        ma, mb = pooled_metrics(y, oof[a]), pooled_metrics(y, oof[b])
        lo, hi = ci(boot["auprc"])
        rlo, rhi = ci(boot["auroc"])
        rows.append({
            "comparison": f"{a} vs {b}", "a": a, "b": b, "role": role,
            "delta_auprc": ma["auprc"] - mb["auprc"], "delta_auprc_lo": lo, "delta_auprc_hi": hi,
            "p_boot_one_sided": float(np.mean(boot["auprc"] <= 0)),
            "delta_auroc": ma["auroc"] - mb["auroc"], "delta_auroc_lo": rlo, "delta_auroc_hi": rhi,
            "nb_corrected_t": t, "nb_corrected_p": p,
        })
    return pd.DataFrame(rows)


def error_breakdown(y_all, y, oof_set, spec=0.90):
    """At the threshold giving the target specificity: share of each negative
    class flagged positive, and sensitivity for isolated vs co-labelled PAC."""
    isolated = (y == 1) & (y_all.sum(1) == 1)
    colab = (y == 1) & (y_all.sum(1) > 1)
    groups = {f"negative {c}": (y == 0) & (y_all[:, j] == 1) for j, c in enumerate(CLASSES) if c != "PAC"}
    groups["PAC isolated"] = isolated
    groups["PAC co-labelled"] = colab
    rates = {g: [] for g in groups}
    for s in oof_set:
        pred = s > np.quantile(s[y == 0], spec)
        for g, mask in groups.items():
            rates[g].append(pred[mask].mean() if mask.any() else np.nan)
    return pd.DataFrame([{"group": g, "n": int(groups[g].sum()), "flagged_rate": float(np.mean(v))}
                         for g, v in rates.items()])
