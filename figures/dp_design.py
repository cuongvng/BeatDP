"""DP design ablation, redrawn for readability (img/fig_dp_design).

Each group is one design question. The option used in RR + DP is drawn in blue
at zero; each alternative is a paired AUPRC difference with its 95% bootstrap
CI, coloured by outcome: orange if the CI is below zero (worse), aqua if above
zero (better), grey if it includes zero (no clear difference).

Usage: python -m figures.dp_design   # after experiments.dp_ablations
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from beatdp import figstyle as fs

fs.apply()
ABL_DIR = Path("outputs/dp_ablations/raw250_full")

# (question, label of the option used in RR + DP, [(arm, label), ...])
GROUPS = [
    ("Where is the beat window anchored?", "R peak, R−250 to R+450 ms", [
        ("RR+DPp", "R peak, P region only (R−250 to R−50 ms)"),
        ("RR+DPPw", "P peak, P wave (P ± 60 ms)"),
        ("RR+DPPqrs", "P peak, P to QRS end"),
        ("RR+DPPst", "P peak, P to ST end"),
    ]),
    ("Beat-aligned DP or sliding matrix profile?", "Beat-aligned DP", [
        ("RR+MP", "Sliding MP instead of DP"),
        ("RR+DP+MP", "Sliding MP added to DP"),
    ]),
    ("Which DP statistics?", "Min, mean and max", [
        ("RR+DPmin", "MinDP only"),
        ("RR+DPmean", "MeanDP only"),
        ("RR+DPmax", "MaxDP only"),
    ]),
    ("What is each beat compared with?", "Other beats of the recording", [
        ("RR+AB", "Training-set normal beats"),
        ("RR+MED", "Recording's median beat"),
        ("RR+AB+MED", "Both templates"),
    ]),
    ("Normalize beat windows?", "z-normalized", [
        ("RR+DPraw", "Not normalized"),
    ]),
]

WORSE, BETTER, SAME, USED = fs.SERIES[1], fs.SERIES[2], fs.NEUTRAL_DARK, fs.SERIES[0]


def draw(ax, groups, c, s, ref):
    y, ticks, labels, colors = 0.0, [], [], []
    for q, used, arms in groups:
        ax.text(-0.02, y, q, ha="right", va="center", fontsize=7, fontweight="bold", color=fs.TEXT,
                transform=ax.get_yaxis_transform())
        y -= 1
        ax.plot(0, y, "o", color=USED, ms=5.5, mec="white", mew=1, zorder=3)
        ticks.append(y); labels.append(f"{used} (used)"); colors.append(USED)
        ax.text(1.02, y, f"{ref:.3f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=6.5, color=USED)
        y -= 1
        for arm, lab in arms:
            r = c.loc[arm]
            col = WORSE if r.delta_auprc_hi < 0 else BETTER if r.delta_auprc_lo > 0 else SAME
            ax.plot([r.delta_auprc_lo, r.delta_auprc_hi], [y, y], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(r.delta_auprc, y, "o", color=col, ms=5, mec="white", mew=1, zorder=3)
            ax.text(1.02, y, f"{s.loc[arm, 'auprc']:.3f}", transform=ax.get_yaxis_transform(), ha="left",
                    va="center", fontsize=6.5, color=fs.TEXT_2)
            ticks.append(y); labels.append(lab); colors.append(fs.TEXT_2)
            y -= 1
        y -= 0.5
    ax.axvline(0, color=USED, lw=0.9, zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.5)
    for t, col in zip(ax.get_yticklabels(), colors):
        t.set_color(col)
    ax.text(1.02, 0.6, "AUPRC", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.5,
            color=fs.TEXT_2)
    ax.set_xlim(-0.118, 0.05)
    ax.set_xticks([-0.1, -0.05, 0, 0.05], ["−0.10", "−0.05", "0", "+0.05"], fontsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return y


def main():
    c = pd.read_csv(ABL_DIR / "comparisons_vs_rr_dp.csv")
    c = c[c.b == "RR+DP"].set_index("a")
    s = pd.read_csv(ABL_DIR / "summary.csv").set_index("feature_set")
    ref = s.loc["RR+DP", "auprc"]

    halves = [[GROUPS[0], GROUPS[1], GROUPS[4]], GROUPS[2:4]]
    n_rows = max(sum(len(g[2]) + 2.5 for g in h) for h in halves)
    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL, 0.16 * n_rows + 0.75), layout="constrained")
    bottom = min(draw(ax, h, c, s, ref) for ax, h in zip(axes, halves))
    for ax in axes:
        ax.set_ylim(bottom + 0.9, 1.2)

    handles = [Line2D([], [], color=col, marker="o", lw=1.6, ms=5, mec="white", label=lab)
               for col, lab in [(USED, "Option used"), (WORSE, "Worse (CI below 0)"),
                                (SAME, "No clear difference"), (BETTER, "Better (CI above 0)")]]
    fig.supxlabel("Change in AUPRC from RR + DP (95% bootstrap CI)", fontsize=7)
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=6.5)
    print(fs.save(fig, "fig_dp_design"))


if __name__ == "__main__":
    main()
