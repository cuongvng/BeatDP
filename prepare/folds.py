"""Ten stratified folds for CPSC2018 (ICBEB2018), following the PTB-XL
benchmark protocol (Strodthoff et al. 2021): folds 1-8 train, 9 validation,
10 test.

The benchmark does not publish its ICBEB fold file; its conversion script
assigns folds in directory-listing order, so the exact folds cannot be
reproduced. This script applies the same procedure, written from the
original paper: iterative stratification (Sechidis, Tsoumakas & Vlahavas,
ECML PKDD 2011) over the diagnostic labels plus sex and age band (<20,
20-40, 40-60, 60-80, >=80), one record per patient (patient IDs are not
released), records in ID order, seed 0. The folds therefore match the
benchmark's design, not its exact membership.

Writes data/processed/cpsc/icbeb_folds.csv (record, strat_fold) and prints
the label balance.
Usage: python -m prepare.folds
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE.parent / "data" / "cpsc2018_raw"
N_FOLDS = 10


def demographics(ids):
    hea = {p.stem: p for p in RAW_DIR.glob("g*/*.hea")}
    rows = []
    for rid in ids:
        age, sex = np.nan, "unknown"
        for line in hea[rid].read_text().splitlines():
            if line.startswith("# Age:"):
                v = line.split(":", 1)[1].strip()
                age = float(v) if v.replace(".", "", 1).isdigit() else np.nan
            elif line.startswith("# Sex:"):
                sex = line.split(":", 1)[1].strip().lower() or "unknown"
        rows.append((age, sex))
    return rows


def age_band(a):
    if np.isnan(a):
        return "age_unknown"
    for hi, name in ((20, "<20"), (40, "20-40"), (60, "40-60"), (80, "60-80")):
        if a < hi:
            return name
    return ">=80"


def iterative_stratification(labels: list[set], n_folds: int, seed: int = 0) -> np.ndarray:
    """Sechidis et al. (2011), Algorithm 1, equal fold ratios."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    classes = sorted(set().union(*labels))
    fold_need = np.full(n_folds, n / n_folds)
    label_need = {c: np.full(n_folds, sum(c in s for s in labels) / n_folds) for c in classes}
    remaining = {c: {i for i, s in enumerate(labels) if c in s} for c in classes}
    fold = np.zeros(n, dtype=int)
    unassigned = set(range(n))

    def assign(i, need):
        best = np.flatnonzero(need == need.max())
        if len(best) > 1:
            best = best[fold_need[best] == fold_need[best].max()]
        j = int(rng.choice(best)) if len(best) > 1 else int(best[0])
        fold[i] = j + 1
        fold_need[j] -= 1
        for c in labels[i]:
            label_need[c][j] -= 1
            remaining[c].discard(i)
        unassigned.discard(i)

    while any(remaining.values()):
        c = min((c for c in classes if remaining[c]), key=lambda c: len(remaining[c]))
        for i in sorted(remaining[c]):
            assign(i, label_need[c])
    for i in sorted(unassigned):  # records without any label
        assign(i, fold_need)
    return fold


def main():
    raw = joblib.load(HERE.parent / "data" / "processed" / "cpsc" / "cpsc2018_raw_II_V1.joblib")
    ids, y, classes = list(raw["ids"]), np.asarray(raw["y"]), raw["classes"]
    order = np.argsort(ids)
    demo = demographics(ids)
    labels = []
    for i in range(len(ids)):
        s = {classes[j] for j in np.flatnonzero(y[i])}
        s |= {f"sex_{demo[i][1]}", age_band(demo[i][0])}
        labels.append(s)
    fold_sorted = iterative_stratification([labels[i] for i in order], N_FOLDS)
    fold = np.empty(len(ids), dtype=int)
    fold[order] = fold_sorted
    out = pd.DataFrame({"record": ids, "strat_fold": fold})
    out.to_csv(HERE.parent / "data" / "processed" / "cpsc" / "icbeb_folds.csv", index=False)

    bal = pd.DataFrame(y, columns=classes).assign(fold=fold).groupby("fold").agg(["sum"])
    bal.columns = classes
    bal.insert(0, "records", pd.Series(fold).value_counts().sort_index().to_numpy())
    print(bal.to_string())


if __name__ == "__main__":
    main()
