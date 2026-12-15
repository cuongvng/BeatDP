"""Two-panel external-validation figure (img/fig_external_validation, PDF + PNG).

Panels: (a) AUROC and (b) AUPRC on the CPSC2018 test fold (full length and cut to
10 s) and on four external sets, all models trained on CPSC2018 folds 1-9 only.
panel_internal and panel_drop draw the alternative four-panel layout.

One colour rule across all panels: BeatDP blue, RR+DP orange, ResNet (dilated,
lead II) aqua, every other model grey.

Usage: python -m figures.external_validation   # after experiments.external_validation
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from beatdp import figstyle as fs
from experiments.external_validation import INT, INT10

import matplotlib.pyplot as plt  # noqa: E402

fs.apply()
BENCH, EXT = Path("outputs/benchmark"), Path("outputs/external")
PREV = 0.0896
COLOR = {"RR+MORPH+DP+DPp": fs.SERIES[0], "RR+DP": fs.SERIES[1], "ResNet": fs.SERIES[2],
         "ResNet (lead II)": fs.SERIES[2]}
ORDER = ["RR+MORPH+DP+DPp", "RR+DP", "RR+MORPH", "RR", "MiniRocket", "xresnet1d101", "InceptionTime", "ResNet"]
MARKER = {"RR+MORPH+DP+DPp": "s", "RR+DP": "o", "ResNet": "D", "RR+MORPH": "^", "RR": "v",
          "MiniRocket": "<", "xresnet1d101": ">", "InceptionTime": "P"}
SHORT = {INT: "Full\nlength", INT10: "Cut to\n10 s", "PTB-XL": "PTB-XL", "Georgia": "Georgia",
         "Chapman-Shaoxing": "Chapman", "Ningbo": "Ningbo"}


def colour(m):
    return COLOR.get(m, fs.NEUTRAL)


def label(ax, letter, title, pad=4):
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=7.5, color=fs.TEXT, pad=pad)


def panel_internal(ax, bench):
    b = bench.sort_values("auprc")
    yy = np.arange(len(b))
    for y_, r in zip(yy, b.itertuples()):
        col, hl = colour(r.model), r.model in COLOR
        ax.plot([r.auprc_lo, r.auprc_hi], [y_, y_], color=col, lw=1.5 if hl else 1.1, solid_capstyle="round")
        ax.plot(r.auprc, y_, "o", color=col, ms=4.5 if hl else 3.5, mec="white", mew=0.8, zorder=3)
    ax.set_yticks(yy)
    ax.set_yticklabels(b.model, fontsize=6.5)
    ax.axvline(PREV, color=fs.NEUTRAL, lw=0.8, ls="--")
    ax.text(PREV + 0.015, yy[-1], "prevalence", fontsize=6, color=fs.TEXT_2, va="center")
    ax.set_xlim(0, 0.85)
    ax.set_ylim(-0.7, len(b) - 0.3)
    ax.set_xlabel("AUPRC, 5-fold out-of-fold (95% CI)")
    ax.grid(axis="y", visible=False)


def panel_external(ax, summ, met):
    ds = [d for d in SHORT if d in set(summ.dataset)]
    off = np.linspace(-0.32, 0.32, len(ORDER))
    for o, m in zip(off, ORDER):
        d = summ[summ.model == m].set_index("dataset").loc[ds]
        x = np.arange(len(ds)) + o
        hl = m in COLOR
        ax.vlines(x, d[f"{met}_lo"], d[f"{met}_hi"], color=colour(m), lw=1.2 if hl else 0.8, alpha=1 if hl else 0.8)
        ax.plot(x, d[met], MARKER[m], color=colour(m), ms=4.6 if hl else 4.4, mec="white", mew=0.4, label=m,
                zorder=3 if hl else 2)
    if met == "auprc":
        prev = summ[summ.model == ORDER[0]].set_index("dataset").loc[ds, "prevalence"]
        ax.hlines(prev, np.arange(len(ds)) - 0.42, np.arange(len(ds)) + 0.42, color=fs.TEXT_2, lw=0.8, ls=":",
                  label="Prevalence")
        ax.set_ylim(0, 1)
    ax.axvline(1.5, color=fs.NEUTRAL, lw=0.6)
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels([SHORT[d] for d in ds], fontsize=6)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel({"auroc": "AUROC (95% CI)", "auprc": "AUPRC (95% CI)"}[met])
    ax.text(0.5, 1.01, "Held-out CPSC2018", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6,
            color=fs.TEXT_2)
    ax.text(3.5, 1.01, "Other datasets (never seen in training)", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6,
            color=fs.TEXT_2)


def panel_drop(a1, a2, drops, margin):
    drops = drops.set_index("set")
    sets = list(drops.index)
    y = np.arange(len(sets))[::-1]
    for dy, key, m in ((0.14, "drop_beatdp", "RR+MORPH+DP+DPp"), (-0.14, "drop_resnet", "ResNet")):
        a1.hlines(y + dy, drops[f"{key}_lo"], drops[f"{key}_hi"], color=colour(m), lw=1.5)
        a1.plot(drops[key], y + dy, "o", color=colour(m), ms=4.5, mec="white", mew=0.8, label=m)
    a1.axvline(0, color=fs.NEUTRAL, lw=0.8)
    a1.set_xlabel("AUROC drop\n(95% CI)")
    a1.set_yticks(y)
    a1.set_yticklabels([f"{s}\n{int(drops.loc[s, 'n_pos'])} PAC / {int(drops.loc[s, 'n']):,}" for s in sets], fontsize=6.5)
    a1.legend(loc="center right", bbox_to_anchor=(1, 0.5), fontsize=6)
    a2.hlines(y, drops.delta_lo, drops.delta_hi, color=fs.TEXT, lw=1.5)
    a2.plot(drops.delta, y, "o", color=fs.TEXT, ms=4.5, mec="white", mew=0.8)
    a2.axvline(0, color=fs.NEUTRAL, lw=0.8)
    a2.axvline(margin, color=fs.SERIES[1], lw=0.9, ls="--")
    a2.text(margin, 1.01, f" +{margin:.2f}", transform=a2.get_xaxis_transform(), fontsize=6, color=fs.TEXT_2,
            va="bottom")
    a2.set_xlabel("Difference in drop,\nBeatDP − ResNet")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)


def main():
    summ = pd.read_csv(EXT / "summary.csv")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL, 2.7), layout="constrained")
    panel_external(ax_a, summ, "auroc")
    panel_external(ax_b, summ, "auprc")
    label(ax_a, "a", "AUROC", pad=12)
    label(ax_b, "b", "AUPRC", pad=12)
    h, l = ax_b.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=9, fontsize=6, handletextpad=0.2, columnspacing=0.9, markerscale=1.3)
    print(fs.save(fig, "fig_external_validation"))


if __name__ == "__main__":
    main()
