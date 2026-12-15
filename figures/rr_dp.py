"""Figures for the RR / DP and template-join analyses, and the method figure
(saved to img/ as PDF + PNG).

Colour follows the entity in every figure:
  RR (timing baseline)        dark grey
  RR+DP (self-join)           blue   (slot 1)
  RR+DP+DPp (+ P-region DP)   orange (slot 2)
  RR+DP+AB (+ template join)  aqua   (slot 3)
  shuffled controls           light grey

Usage: python -m figures.rr_dp --dataset raw250_full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from beatdp import figstyle as fs
from beatdp import evaluation as ev

fs.apply()
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {"RR": fs.NEUTRAL_DARK, "RR+DP": fs.SERIES[0], "RR+DP+DPp": fs.SERIES[1], "RR+DP+AB": fs.SERIES[2],
         "control": fs.NEUTRAL}
LABEL = {"RR": "RR timing", "DP": "DP only", "RR+DP": "RR + DP", "RR+DPraw": "RR + DP (non-normalized)",
         "RR+DP+DPp": "RR + DP + P-region DP", "RR+AB": "RR + AB (template join)",
         "RR+DP+AB": "RR + DP + AB", "RR+DPraw+ABraw": "RR + DP + AB (non-normalized)",
         "RR+DP+DPp+AB+ABp": "RR + DP + AB, + P-region"}
COND_LABEL = {"raw100_10s": "100 Hz, 10 s", "raw250_10s": "250 Hz, 10 s", "raw250_full": "250 Hz, full length"}


def fig_delta_auprc(rrdp: Path, name: str):
    """Paired ΔAUPRC with 95% bootstrap CIs: main comparison, exploratory, shuffled control."""
    c = pd.read_csv(rrdp / "comparisons.csv")
    ctrl = c[c.comparison.str.startswith("RR+DPperm")]
    rows = [
        ("RR + DP vs RR", c[c.comparison == "RR+DP vs RR"].iloc[0], COLOR["RR+DP"]),
        ("RR + DP (non-normalized) vs RR", c[c.comparison == "RR+DPraw vs RR"].iloc[0], COLOR["RR+DP"]),
        ("+ P-region DP vs RR + DP", c[c.comparison == "RR+DP+DPp vs RR+DP"].iloc[0], COLOR["RR+DP+DPp"]),
    ]
    fig, ax = plt.subplots(figsize=(fs.SINGLE_COL, 1.9))
    ys = np.arange(len(rows) + 1)[::-1]
    for y, (lab, r, col) in zip(ys, rows):
        ax.plot([r.delta_auprc_lo, r.delta_auprc_hi], [y, y], color=col, lw=1.5, solid_capstyle="round")
        ax.plot(r.delta_auprc, y, "o", color=col, ms=5, mec="white", mew=1)
    # Shuffled control: one row, each permutation as a light dot, CI range of the mean.
    y = ys[-1]
    ax.plot([ctrl.delta_auprc_lo.min(), ctrl.delta_auprc_hi.max()], [y, y], color=COLOR["control"], lw=1.5)
    ax.plot(ctrl.delta_auprc, [y] * len(ctrl), "o", color=COLOR["control"], ms=4, mec="white", mew=0.8)
    labels = [r[0] for r in rows] + [f"Control: RR + shuffled DP vs RR ({len(ctrl)} shuffles)"]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.axvline(0, color=fs.NEUTRAL, lw=0.8, zorder=0)
    ax.set_xlabel("Difference in AUPRC (95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    return fs.save(fig, name)


def _mean_pr(y, oof, grid=np.linspace(0, 1, 201)):
    precs = []
    for s in oof:
        p, r, _ = precision_recall_curve(y, s)
        order = np.argsort(r)
        precs.append(np.interp(grid, r[order], np.maximum.accumulate(p[order][::-1])[::-1]))
    return grid, np.mean(precs, 0)


def fig_pr_curves(rrdp: Path, name: str, arms=("RR", "RR+DP", "RR+DP+DPp"), extra=None):
    df = pd.read_csv(rrdp / "oof_scores.csv")
    s = pd.read_csv(rrdp / "summary.csv").set_index("feature_set")
    y = df["y"].to_numpy()
    fig, ax = plt.subplots(figsize=(fs.SINGLE_COL, 2.6))
    for arm in arms:
        oof = np.vstack([df[f"{arm}_rep{r}"] for r in range(ev.N_REPEATS)])
        r, p = _mean_pr(y, oof)
        ax.plot(r, p, color=COLOR[arm], lw=1.5, label=f"{LABEL[arm]} (AUPRC {s.loc[arm, 'auprc']:.2f})")
    if extra is not None:
        extra(ax, y)
    ax.axhline(y.mean(), color=fs.NEUTRAL, lw=0.8, ls="--")
    ax.text(0.01, y.mean() + 0.015, f"prevalence {y.mean():.3f}", ha="left", va="bottom", color=fs.TEXT_2,
            fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.13))
    return fs.save(fig, name)


def fig_conditions(name: str):
    path = Path("outputs/rr_dp")
    conds = [c for c in ("raw100_10s", "raw250_10s", "raw250_full") if (path / c / "summary.csv").exists()]
    if len(conds) < 2:
        return None
    arms = ("RR", "RR+DP", "RR+DP+DPp")
    fig, ax = plt.subplots(figsize=(fs.SINGLE_COL, 2.3))
    x = np.arange(len(conds))
    off = np.linspace(-0.18, 0.18, len(arms))
    for k, arm in enumerate(arms):
        vals = [pd.read_csv(path / c / "summary.csv").set_index("feature_set").loc[arm] for c in conds]
        mid = np.array([v.auprc for v in vals])
        lo = mid - np.array([v.auprc_lo for v in vals])
        hi = np.array([v.auprc_hi for v in vals]) - mid
        ax.errorbar(x + off[k], mid, yerr=[lo, hi], fmt="o", color=COLOR[arm], ms=5, mec="white", mew=1,
                    elinewidth=1.5, capsize=0, label=LABEL[arm])
    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABEL[c] for c in conds])
    ax.set_ylabel("AUPRC (95% bootstrap CI)")
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=1)
    return fs.save(fig, name)


def fig_error_breakdown(rrdp: Path, dataset: str, name: str, arms=("RR", "RR+DP", "RR+DP+DPp")):
    """Share of each negative class flagged as PAC at specificity 0.90."""
    from beatdp import data as pac_data
    _, _, y_all, _ = pac_data.load(dataset)
    if y_all is None:
        import joblib
        y_all = np.asarray(joblib.load(pac_data.LOCAL_Y))
    df = pd.read_csv(rrdp / "oof_scores.csv")
    y = df["y"].to_numpy()
    tabs = {a: ev.error_breakdown(y_all, y, np.vstack([df[f"{a}_rep{r}"] for r in range(ev.N_REPEATS)]))
            .set_index("group") for a in arms}
    neg = tabs["RR+DP"][tabs["RR+DP"].index.str.startswith("negative")].copy()
    neg["cls"] = neg.index.str.replace("negative ", "", regex=False).str.replace("VEB", "PVC")
    neg = neg.sort_values("flagged_rate")
    fig, ax = plt.subplots(figsize=(fs.SINGLE_COL, 2.4))
    yy = np.arange(len(neg))
    for arm, dy in zip(arms, (-0.2, 0, 0.2)):
        ax.plot(tabs[arm].loc[neg.index, "flagged_rate"], yy + dy, "o", color=COLOR[arm], ms=4.5,
                mec="white", mew=0.8, label=LABEL[arm])
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{c} (n={n})" for c, n in zip(neg.cls, neg.n)])
    ax.set_xlabel("Share flagged as PAC at specificity 0.90")
    ax.axvline(0.10, color=fs.NEUTRAL, lw=0.8, ls="--", zorder=0)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return fs.save(fig, name)


def fig_template_join(tjdir: Path, name: str):
    c = pd.read_csv(tjdir / "comparisons.csv")
    h = pd.read_csv(tjdir / "subgroup_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL, 2.0), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    rows = [("Swap: RR + AB vs RR + DP", "RR+AB vs RR+DP"), ("Add: RR + DP + AB vs RR + DP", "RR+DP+AB vs RR+DP"),
            ("Non-normalized DP + AB vs DP + AB", "RR+DPraw+ABraw vs RR+DP+AB")]
    for y, (lab, key) in zip(range(len(rows))[::-1], rows):
        r = c[c.comparison == key].iloc[0]
        ax.plot([r.delta_auprc_lo, r.delta_auprc_hi], [y, y], color=COLOR["RR+DP+AB"], lw=1.5)
        ax.plot(r.delta_auprc, y, "o", color=COLOR["RR+DP+AB"], ms=5, mec="white", mew=1)
    ax.set_yticks(range(len(rows))[::-1])
    ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(0, color=fs.NEUTRAL, lw=0.8, zorder=0)
    ax.set_xlabel("Difference in AUPRC (95% CI)")
    ax.set_title("a  Template join, all records", loc="left")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    hh = h[h.comparison == "RR+DP+AB vs RR+DP"].reset_index(drop=True)
    for y, r in zip(range(len(hh))[::-1], hh.itertuples()):
        ax.plot([r.delta_lo, r.delta_hi], [y, y], color=COLOR["RR+DP+AB"], lw=1.5)
        ax.plot(r.delta, y, "o", color=COLOR["RR+DP+AB"], ms=5, mec="white", mew=1)
    ax.set_yticks(range(len(hh))[::-1])
    ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(hh.group, hh.n)])
    ax.axvline(0, color=fs.NEUTRAL, lw=0.8, zorder=0)
    ax.set_xlabel("Difference in sensitivity at specificity 0.90 (95% CI)")
    ax.set_title("b  RR + DP + AB vs RR + DP, by PAC subgroup", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2)
    return fs.save(fig, name)


def _pipeline_schematic(ax):
    """Panel a of Fig. 1: the BeatDP pipeline as boxes and arrows (axes coordinates 0-1)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    ax.set_axis_off()
    ax.set_xlim(-0.005, 1.005)
    ax.set_ylim(0, 1)
    fsz = 6

    def box(x, y, w, h, text, edge=fs.NEUTRAL, face="white", bold_first=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc=face, ec=edge, lw=0.8, mutation_aspect=0.25))
        lines = text.split("\n")
        if bold_first and len(lines) > 1:
            ax.text(x + w / 2, y + h / 2, lines[0] + "\n", ha="center", va="center", fontsize=fsz,
                    color=fs.TEXT, fontweight="bold", linespacing=1.3)
            ax.text(x + w / 2, y + h / 2, "\n" + "\n".join(lines[1:]), ha="center", va="center",
                    fontsize=fsz, color=fs.TEXT_2, linespacing=1.3)
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fsz, color=fs.TEXT,
                    linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                     color=fs.NEUTRAL_DARK, lw=0.6, shrinkA=0, shrinkB=1))

    ym, h = 0.33, 0.26
    cy = ym + h / 2
    chain = [(0.000, 0.120, "Single-lead ECG\nlead II, 250 Hz"), (0.140, 0.085, "Band-pass\n0.5–40 Hz"),
             (0.245, 0.080, "R-peak\ndetection")]
    for k, (x, w, t) in enumerate(chain):
        box(x, ym, w, h, t)
        if k:
            px, pw, _ = chain[k - 1]
            arrow(px + pw, cy, x, cy)
    blue_face = "#e9f2fc"
    blocks = [("RR timing (15)\nprematurity, pauses, variability", fs.NEUTRAL, "white"),
              ("MORPH (20)\nP, R, T amplitude, QRS width", fs.NEUTRAL, "white"),
              ("DP (15): beat self-join\nR − 250 to R + 450 ms", fs.SERIES[0], blue_face),
              ("DPp (15): P-window self-join\nR − 250 to R − 50 ms", fs.SERIES[0], blue_face)]
    bx, bw, bh, gap, top = 0.37, 0.245, 0.2, 0.04, 0.96
    for k, (txt, edge, face) in enumerate(blocks):
        y = top - (k + 1) * bh - k * gap
        box(bx, y, bw, bh, txt, edge=edge, face=face, bold_first=True)
        arrow(0.325, cy, bx, y + bh / 2)
        arrow(bx + bw, y + bh / 2, 0.65, cy)
    tail = [(0.65, 0.12, "Recording-level\nsummaries", fs.NEUTRAL), (0.79, 0.085, "LightGBM\n65 features", fs.SERIES[0]),
            (0.895, 0.105, "PAC score +\nSHAP on beats", fs.NEUTRAL)]
    for k, (x, w, t, e) in enumerate(tail):
        box(x, ym, w, h, t, edge=e)
        if k:
            px, pw, _, _ = tail[k - 1]
            arrow(px + pw, cy, x, cy)
    ax.text(0.0, 1.0, "a  BeatDP pipeline", ha="left", va="bottom", fontsize=8, color=fs.TEXT)


def fig_method_example(dataset: str, name: str):
    """Worked example on one PAC record: ECG with beats, per-beat prematurity,
    self-join MinDP and AB-join distance to normal beats, and an overlay of the
    z-normalized beat windows."""
    from beatdp import data as pac_data
    from beatdp.features import POST_R_S, PRE_R_S, _znorm, bandpass, detect_r_peaks, per_beat_dp
    from experiments.template_join import record_beats

    signals, rate, y_all, ids = pac_data.load(dataset)
    det = pac_data.DETECTOR_BY_FS[rate]
    feats = pd.read_csv(Path("outputs/rr_dp") / dataset / "features.csv")
    oof = pd.read_csv(Path("outputs/rr_dp") / dataset / "oof_scores.csv")
    score = np.mean([oof[f"RR+DP_rep{r}"] for r in range(ev.N_REPEATS)], axis=0)
    y = y_all[:, ev.PAC]
    iso = y_all.sum(1) == 1
    dur = np.array([len(s) / rate for s in signals])
    cand = np.flatnonzero((y == 1) & iso & (feats.rr_n_premature.to_numpy() == 1) & (dur <= 12))
    i = int(cand[np.argmax(score[cand])])

    # Template pool: normal beats from other NORM records (illustration only).
    norm = [j for j in np.flatnonzero(y_all[:, ev.CLASSES.index("NORM")] == 1)[:400] if j != i]
    pool = np.concatenate([b["z"] for b in (record_beats(signals[j], rate, det) for j in norm) if b is not None])
    pool = pool[np.random.default_rng(0).choice(len(pool), min(2000, len(pool)), replace=False)]

    f = bandpass(np.asarray(signals[i], float), rate)
    r = detect_r_peaks(f, rate, det)
    a, b = int(round(PRE_R_S * rate)), int(round(POST_R_S * rate))
    keep = [k for k, rk in enumerate(r) if rk - a >= 0 and rk + b <= len(f)]
    w = np.asarray([f[r[k] - a: r[k] + b] for k in keep])
    wz = _znorm(w)
    mindp = per_beat_dp(w)[:, 0]
    ab = np.sqrt(np.maximum(((wz[:, None, :] - pool[None]) ** 2).sum(-1), 0)).min(1)
    rr = np.diff(r) / rate
    prem = np.array([rr[k - 1] / np.median(rr) if k >= 1 else np.nan for k in keep])
    hi = int(np.nanargmin(prem))
    tr = r[keep] / rate

    fig = plt.figure(figsize=(fs.DOUBLE_COL, 5.3))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.75, 3.3], hspace=0.2)
    axs = fig.add_subplot(outer[0])
    pos = axs.get_position()
    axs.set_position([0.02, pos.y0, 0.88, pos.height])
    _pipeline_schematic(axs)
    gs = outer[1].subgridspec(4, 2, width_ratios=[3.2, 1], height_ratios=[1.6, 0.75, 0.75, 0.75], hspace=0.35, wspace=0.25)
    ax0 = fig.add_subplot(gs[0, 0])
    t = np.arange(len(f)) / rate
    ax0.plot(t, f, color=fs.NEUTRAL_DARK, lw=0.7)
    ax0.axvspan(tr[hi] - PRE_R_S, tr[hi] + POST_R_S, color=fs.SERIES[1], alpha=0.15, lw=0)
    ax0.text(tr[hi], f.max() * 1.02, "premature beat", color=fs.TEXT, ha="center", va="bottom", fontsize=7)
    ax0.set_yticks([])
    ax0.spines["left"].set_visible(False)
    ax0.grid(False)
    ax0.set_title(f"b  PAC record {ids[i]} (lead II, {rate} Hz)", loc="left")
    ax0.set_ylim(f.min() * 1.1, f.max() * 1.35)
    ax0.tick_params(labelbottom=False)
    rows = [(prem, "Pre-RR / median RR", 1.0), (mindp, "Self-join MinDP", None), (ab, "AB-join to normal beats", None)]
    for k, (vals, lab, ref) in enumerate(rows):
        ax = fig.add_subplot(gs[k + 1, 0], sharex=ax0)
        colors = [fs.SERIES[1] if j == hi else fs.NEUTRAL for j in range(len(vals))]
        ax.vlines(tr, 0 if ref is None else ref, vals, colors=colors, lw=1.2)
        ax.scatter(tr, vals, c=colors, s=14, zorder=3, edgecolors="white", linewidths=0.6)
        if ref is not None:
            ax.axhline(ref, color=fs.NEUTRAL, lw=0.6, zorder=0)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelbottom=(k == 2))
        ax.locator_params(axis="y", nbins=3)
    ax.set_xlabel("Time (s)")
    axo = fig.add_subplot(gs[:, 1])
    tw = (np.arange(w.shape[1]) - a) / rate * 1000
    for j in range(len(wz)):
        if j != hi:
            axo.plot(tw, wz[j], color=fs.NEUTRAL, lw=0.6, alpha=0.8)
    axo.plot(tw, wz[hi], color=fs.SERIES[1], lw=1.5)
    axo.text(0.97, 0.11, "premature beat", color=fs.TEXT, transform=axo.transAxes, ha="right", va="bottom", fontsize=7)
    axo.text(0.97, 0.03, "other beats", color=fs.TEXT_2, transform=axo.transAxes, ha="right", va="bottom", fontsize=7)
    axo.set_ylim(wz.min() - 1.6, wz.max() + 0.3)
    axo.set_xlabel("Time from R peak (ms)")
    axo.set_yticks([])
    axo.spines["left"].set_visible(False)
    axo.set_title("c  z-normalized beat windows", loc="left")
    return fs.save(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="raw250_full")
    args = ap.parse_args()
    rrdp = Path("outputs/rr_dp") / args.dataset
    tjdir = Path("outputs/template_join") / args.dataset
    tag = args.dataset
    made = [
        fig_delta_auprc(rrdp, f"fig_rr_dp_delta_auprc_{tag}"),
        fig_pr_curves(rrdp, f"fig_rr_dp_pr_curves_{tag}"),
        fig_conditions("fig_conditions"),
        fig_error_breakdown(rrdp, args.dataset, f"fig_false_positives_by_class_{tag}"),
    ]
    if tjdir.exists():
        made.append(fig_template_join(tjdir, f"fig_template_join_{tag}"))
    made.append(fig_method_example(args.dataset, f"fig_method_example_{tag}"))
    for m in made:
        if m:
            print(m)


if __name__ == "__main__":
    main()
