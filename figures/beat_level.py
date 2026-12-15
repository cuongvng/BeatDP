"""Figures for beat-level detection (img/, PDF + PNG).

fig_beat_burden: (a) beat-level SVEB sensitivity vs PPV per database for
BeatDP (Model A) with record-bootstrap CIs and the de Chazal 2004 reference;
(b) end-to-end burden agreement (Model B), log axes; (c) normal-template join
on S beats with another S beat nearby. Databases use the series palette (DS2
blue, SVDB orange, INCART aqua); reference marks are neutral.

Usage: python -m figures.beat_level   # after experiments.beat_level
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from beatdp import figstyle as fs
from experiments.beat_level import DECHAZAL, MAIN_ARM

import matplotlib.pyplot as plt  # noqa: E402

fs.apply()
OUT = Path("outputs/beat_level")
DBC = {"DS2": fs.SERIES[0], "SVDB": fs.SERIES[1], "INCART": fs.SERIES[2]}
LABEL = {"DS2": "MIT-BIH DS2", "SVDB": "SVDB", "INCART": "INCART"}


def main():
    beats = pd.read_csv(OUT / "beat_metrics.csv")
    res = json.load(open(OUT / "result.json"))

    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL * 0.66, 2.5), gridspec_kw={"width_ratios": [1, 0.8]})

    ax = axes[0]
    a = beats[(beats.model == "A (annotated)") & (beats.arm == MAIN_ARM)]
    for _, r in a.iterrows():
        ax.errorbar(r.ppv, r.se, xerr=[[r.ppv - r.ppv_lo], [r.ppv_hi - r.ppv]],
                    yerr=[[r.se - r.se_lo], [r.se_hi - r.se]], fmt="o", ms=4, color=DBC[r.set],
                    elinewidth=0.8, capsize=0, label=LABEL[r.set])
    ax.plot(DECHAZAL["ppv"], DECHAZAL["se"], marker="*", ms=8, color=fs.NEUTRAL_DARK, ls="none")
    ax.annotate("de Chazal 2004\n(DS2)", (DECHAZAL["ppv"], DECHAZAL["se"]), xytext=(0.6, 0.68),
                fontsize=6, color=fs.NEUTRAL_DARK, arrowprops=dict(arrowstyle="-", color=fs.NEUTRAL, lw=0.6))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="PPV", ylabel="Sensitivity")
    ax.set_title("a  Beat-level SVEB (BeatDP beat features)", loc="left")
    ax.legend(loc="lower right", fontsize=6, frameon=False, handletextpad=0.2)

    ax = axes[1]
    tj = res["template_join_beat"]
    ax.bar([0, 1], [tj["sens_b"], tj["sens_a"]], color=[fs.NEUTRAL, fs.SERIES[0]], width=0.6)
    ax.set_xticks([0, 1], ["BeatDP", "BeatDP\n+AB"])
    ax.set(ylim=(0, 1), ylabel="Sensitivity at specificity 0.98")
    lo, hi = tj["ci95"]
    ax.text(0.5, 0.92, f"Δ +{tj['delta']:.3f}\n[{lo:.3f}, {hi:.3f}]\nn = {tj['n_twin_S']:,} beats", ha="center", va="top", fontsize=6.5,
            transform=ax.get_xaxis_transform())
    ax.set_title("b  Normal-template join, twin S beats", loc="left")
    fig.tight_layout()
    fs.save(fig, "fig_beat_level", rename=False)


def supp_followup():
    """Follow-ups: discrimination vs agreement for the unseen-database models (RR+DP)."""
    from experiments.beat_level_followup import UNSEEN
    m = pd.read_csv(OUT / "followup" / "followup_metrics.csv")
    rc = pd.read_csv(OUT / "followup" / "followup_recalibration.csv")
    main_b = pd.read_csv(OUT / "beat_metrics.csv")
    bst = pd.read_csv(OUT / "burden_stats.csv")
    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL * 0.75, 2.4))
    x = np.arange(len(UNSEEN))
    w = 0.26
    cfg = [("DS1 only (original)", fs.NEUTRAL), ("Unseen-database training", fs.SERIES[0]),
           ("Unseen + recalibrated", fs.SERIES[1])]
    for j, (lab, c) in enumerate(cfg):
        au, icc = [], []
        for t, tr in UNSEEN.items():
            if j == 0:
                au.append(main_b[(main_b.model == "B (end to end)") & (main_b.set == t) & (main_b.arm == MAIN_ARM)].auroc.iloc[0])
                icc.append(bst[(bst.model == "B") & (bst.set == t) & (bst.arm == MAIN_ARM)].icc.iloc[0])
            else:
                r = m[(m.model == "B") & (m.train == tr) & (m.test == t) & (m.arm == MAIN_ARM) & (m.variant == "fixed")].iloc[0]
                au.append(r.auroc)
                icc.append(r.icc if j == 1 else rc[(rc.model == "B") & (rc.train == tr) & (rc.test == t)
                                                     & (rc.arm == MAIN_ARM) & (rc.variant == "fixed+recal")].icc.iloc[0])
        if j < 2:
            axes[0].bar(x + (j - 0.5) * w, au, w, color=c, label=lab)
        axes[1].bar(x + (j - 1) * w, icc, w, color=c, label=lab)
    labels = ["MIT-BIH\nDS2", "SVDB", "INCART"]
    axes[0].set(xticks=x, xticklabels=labels, ylim=(0.5, 1), ylabel="Beat-level AUROC")
    axes[0].set_title("a  Discrimination", loc="left")
    axes[1].axhline(0.9, color=fs.NEUTRAL_DARK, lw=0.7, ls="--")
    axes[1].text(2.45, 0.92, "target ICC 0.90", ha="right", fontsize=6, color=fs.NEUTRAL_DARK)
    axes[1].set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel="Burden ICC(A,1)")
    axes[1].set_title("b  Burden agreement", loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, 0.87), fontsize=6, frameon=False)
    fig.tight_layout()
    fs.save(fig, "supp_beat_level_followup")


if __name__ == "__main__":
    main()
