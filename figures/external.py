"""Figures for the external validation (img/, PDF + PNG).

Colour rule (figstyle palette): BeatDP = RR+MORPH+DP+DPp blue (slot 1), RR+DP
(DP-only ablation) orange (slot 2), dilated ResNet (comparator) aqua (slot 3);
every other model in neutral greys.

Usage: python -m figures.external   # after experiments.external_validation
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
OUT = Path("outputs/external")
COLOR = {"RR+MORPH+DP+DPp": fs.SERIES[0], "RR+DP": fs.SERIES[1], "ResNet": fs.SERIES[2]}
ORDER = ["RR+MORPH+DP+DPp", "RR+DP", "RR+MORPH", "RR", "MiniRocket", "xresnet1d101", "InceptionTime", "ResNet"]
SHORT = {INT: "CPSC\ntest", INT10: "CPSC\n10 s", "PTB-XL": "PTB-XL", "Georgia": "Georgia",
         "Chapman-Shaoxing": "Chapman", "Ningbo": "Ningbo"}


def colour(m):
    return COLOR.get(m, fs.NEUTRAL)


def fig_benchmark(summ):
    ds = [d for d in SHORT if d in set(summ.dataset)]
    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL, 2.6))
    off = np.linspace(-0.32, 0.32, len(ORDER))
    for ax, met in zip(axes, ("auroc", "auprc")):
        for o, m in zip(off, ORDER):
            d = summ[summ.model == m].set_index("dataset").loc[ds]
            x = np.arange(len(ds)) + o
            hl = m in COLOR
            ax.vlines(x, d[f"{met}_lo"], d[f"{met}_hi"], color=colour(m), lw=1.2 if hl else 0.8,
                      alpha=1 if hl else 0.8)
            ax.plot(x, d[met], "o", color=colour(m), ms=4 if hl else 3, mec="white", mew=0.6,
                    label=m, zorder=3 if hl else 2)
        if met == "auprc":
            prev = summ[summ.model == ORDER[0]].set_index("dataset").loc[ds, "prevalence"]
            ax.hlines(prev, np.arange(len(ds)) - 0.42, np.arange(len(ds)) + 0.42, color=fs.TEXT_2, lw=0.8, ls=":",
                      label="Prevalence (chance AUPRC)")
            ax.set_ylim(0, 1)
        ax.axvline(1.5, color=fs.NEUTRAL, lw=0.6)
        ax.set_xticks(range(len(ds)))
        ax.set_xticklabels([SHORT[d] for d in ds], fontsize=6.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel({"auroc": "AUROC (95% CI)", "auprc": "AUPRC (95% CI)"}[met])
        ax.text(0.5, 1.02, "Internal", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5,
                color=fs.TEXT_2)
        ax.text(3.5, 1.02, "External (trained on CPSC2018 only)", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=6.5, color=fs.TEXT_2)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.13))
    return fs.save(fig, "fig_external_benchmark")


def fig_auroc_drop(drops, res):
    drops = drops.set_index("set")
    sets = list(drops.index)
    y = np.arange(len(sets))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL, 1.9), sharey=True,
                                 gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.12})
    for dy, key, m in ((0.12, "drop_beatdp", "RR+MORPH+DP+DPp"), (-0.12, "drop_resnet", "ResNet")):
        a1.hlines(y + dy, drops[f"{key}_lo"], drops[f"{key}_hi"], color=colour(m), lw=1.5)
        a1.plot(drops[key], y + dy, "o", color=colour(m), ms=5, mec="white", mew=1, label=m)
    a1.axvline(0, color=fs.NEUTRAL, lw=0.8)
    a1.set_xlabel("AUROC drop, CPSC2018 test fold − external set (95% CI)")
    a1.set_yticks(y)
    a1.set_yticklabels([f"{s}\n(n = {int(drops.loc[s, 'n']):,}, {int(drops.loc[s, 'n_pos'])} positive)" for s in sets],
                       fontsize=6.5)
    a1.legend(loc="lower right")
    a2.hlines(y, drops.delta_lo, drops.delta_hi, color=fs.TEXT, lw=1.5)
    a2.plot(drops.delta, y, "o", color=fs.TEXT, ms=5, mec="white", mew=1)
    a2.axvline(0, color=fs.NEUTRAL, lw=0.8)
    a2.axvline(res["margin"], color=fs.SERIES[1], lw=0.9, ls="--")
    a2.text(res["margin"], 1.01, f" margin +{res['margin']:.2f}", transform=a2.get_xaxis_transform(),
            fontsize=6.5, color=fs.TEXT_2, va="bottom")
    a2.set_xlabel("Δ drop, BeatDP − ResNet (95% CI)")
    return fs.save(fig, "fig_auroc_drop")


def fig_recalibration(rec):
    sets = list(dict.fromkeys(rec.dataset))
    models = ["RR+MORPH+DP+DPp", "ResNet", "RR+DP", "MiniRocket"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL, 2.1))
    off = np.linspace(-0.27, 0.27, len(models))
    for ax, met in zip(axes, ("specificity", "sensitivity")):
        for o, m in zip(off, models):
            d = rec[rec.model == m]
            fx = d[d.threshold_from == "fixed"].set_index("dataset").loc[sets, met]
            rc = d[d.threshold_from == "recal"].set_index("dataset").loc[sets, met]
            x = np.arange(len(sets)) + o
            ax.vlines(x, fx, rc, color=colour(m), lw=0.8, alpha=0.6)
            ax.plot(x, fx, "o", mfc="white", mec=colour(m), ms=4, mew=1)
            ax.plot(x, rc, "o", color=colour(m), ms=4, mec="white", mew=0.6, label=m)
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels([SHORT[d] for d in sets], fontsize=6.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(met.capitalize())
        ax.set_ylim(0, 1.02)
    axes[0].axhline(0.90, color=fs.NEUTRAL, lw=0.8, ls="--")
    h, l = axes[1].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=fs.TEXT_2))
    l.append("Open: CPSC2018 threshold; filled: site threshold")
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.1))
    return fs.save(fig, "supp_recalibration")


def main():
    summ = pd.read_csv(OUT / "summary.csv")
    drops = pd.read_csv(OUT / "auroc_drop.csv")
    res = json.load(open(OUT / "transfer_result.json"))
    rec = pd.read_csv(OUT / "recalibration.csv")
    for p in (fig_benchmark(summ), fig_auroc_drop(drops, res), fig_recalibration(rec)):
        print(p)


if __name__ == "__main__":
    main()
