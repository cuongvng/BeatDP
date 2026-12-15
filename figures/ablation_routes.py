"""Ablation as two routes from RR timing to BeatDP (img/fig_ablation_routes, PDF + PNG).

Alternative to fig_ablation_delta_auprc: instead of one row per paired
difference (each with its own baseline), every feature set is a point at its
pooled 5 x 5 CV AUPRC, and the two orders of adding blocks are drawn as paths
that end at BeatDP. Each step is labelled with its paired AUPRC difference;
steps whose 95% bootstrap CI includes zero are dashed (CIs in
ablation_routes.csv). The shuffled-DP control sits next to BeatDP.

Usage: python -m figures.ablation_routes   # after experiments.ablation_ladder
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from beatdp import figstyle as fs
from beatdp import evaluation as ev
from experiments.ablation_ladder import FULL, N_PERM, TAB

fs.apply()
import matplotlib.pyplot as plt  # noqa: E402

ARMS = ["RR", "RR+DP", "RR+DP+DPp", "RR+MORPH", "RR+MORPH+DP", FULL] + [f"RR+MORPH+DPperm{k}" for k in range(N_PERM)]
ROUTES = {  # name: (nodes, line colour)
    "DP first": (["RR", "RR+DP", "RR+DP+DPp", FULL], fs.SERIES[1]),
    "MORPH first": (["RR", "RR+MORPH", "RR+MORPH+DP", FULL], fs.SERIES[2]),
}
STEP = {("RR", "RR+DP"): "+ DP", ("RR+DP", "RR+DP+DPp"): "+ DPp", ("RR+DP+DPp", FULL): "+ MORPH",
        ("RR", "RR+MORPH"): "+ MORPH", ("RR+MORPH", "RR+MORPH+DP"): "+ DP", ("RR+MORPH+DP", FULL): "+ DPp"}
NODE = {"RR": "RR timing", "RR+DP": "RR + DP", "RR+DP+DPp": "RR + DP + DPp", "RR+MORPH": "RR + MORPH",
        "RR+MORPH+DP": "RR + MORPH + DP", FULL: "BeatDP"}


def main():
    df = pd.read_csv(TAB / "oof_scores.csv")
    folds = pd.read_csv(TAB / "fold_metrics.csv")
    y = df["y"].to_numpy()
    oof = {a: np.vstack([df[f"{a}_rep{r}"] for r in range(ev.N_REPEATS)]) for a in ARMS}
    auprc = {a: ev.pooled_metrics(y, oof[a])["auprc"] for a in ARMS}
    pairs = [(b, a, "step") for a, b in STEP]
    pairs += [(f"RR+MORPH+DPperm{k}", "RR+MORPH", "control") for k in range(N_PERM)]
    c = ev.compare_arms(y, oof, folds, pairs).set_index(["a", "b"])
    c.to_csv(TAB / "ablation_routes.csv")
    print(c[["delta_auprc", "delta_auprc_lo", "delta_auprc_hi"]].round(3).to_string())

    fig, ax = plt.subplots(figsize=(fs.SINGLE_COL * 1.25, 2.8))
    for name, (nodes, col) in ROUTES.items():
        upper = name == "MORPH first"
        for i in range(1, len(nodes)):
            a, b = nodes[i - 1], nodes[i]
            r = c.loc[(b, a)]
            sig = r.delta_auprc_lo > 0
            ax.plot([i - 1, i], [auprc[a], auprc[b]], color=col, lw=1.6 if sig else 1.1, ls="-" if sig else "--",
                    zorder=1)
            mx, my = i - 0.5, 0.5 * (auprc[a] + auprc[b])
            if i == 1:
                off, ha, va = ((-4, 3), "right", "bottom") if upper else ((5, -3), "left", "top")
            elif i == 2:
                off, ha, va = ((0, 4), "center", "bottom") if upper else ((0, -4), "center", "top")
            else:
                off, ha, va = ((-2, 5), "center", "bottom") if upper else ((6, -4), "left", "top")
            ax.annotate(f"{STEP[(a, b)]}  {r.delta_auprc:+.3f}" + ("" if sig else " (CI incl. 0)"), (mx, my),
                        xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=6.3, color=col)
        for i, n in enumerate(nodes[1:-1], start=1):
            ax.plot(i, auprc[n], "o", color=col, ms=4.5, mec="white", mew=0.8, zorder=3)
    ax.plot(0, auprc["RR"], "o", color=fs.NEUTRAL_DARK, ms=5.5, mec="white", mew=0.8, zorder=3)
    ax.annotate(f"RR timing {auprc['RR']:.3f}", (0, auprc["RR"]), xytext=(6, -1), textcoords="offset points",
                fontsize=6.3, color=fs.TEXT_2, va="center")
    ax.plot(3, auprc[FULL], "o", color=fs.SERIES[0], ms=7, mec="white", mew=0.8, zorder=4)
    ax.annotate(f"BeatDP {auprc[FULL]:.3f}", (3, auprc[FULL]), xytext=(7, 0), textcoords="offset points",
                fontsize=6.8, color=fs.SERIES[0], fontweight="bold", va="center")

    perm = [auprc[f"RR+MORPH+DPperm{k}"] for k in range(N_PERM)]
    dperm = float(np.mean([c.loc[(f"RR+MORPH+DPperm{k}", "RR+MORPH")].delta_auprc for k in range(N_PERM)]))
    ax.plot([1, 3], [auprc["RR+MORPH"], np.mean(perm)], color=fs.NEUTRAL, lw=0.9, ls=":", zorder=0)
    ax.plot([3] * N_PERM, perm, "o", mfc="white", mec=fs.NEUTRAL, ms=4, mew=0.9, zorder=2)
    ax.annotate(f"control: DP + DPp\nshuffled (5×) {dperm:+.3f}".replace("-", "−"), (3, np.mean(perm)), xytext=(7, 0),
                textcoords="offset points", fontsize=6, color=fs.TEXT_2, va="center", linespacing=1.1)

    for name, (_, col) in ROUTES.items():
        ax.plot([], [], color=col, lw=1.6, label=name)
    ax.legend(loc="lower right", fontsize=6.3, title="Order of adding blocks", title_fontsize=6.3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["RR timing", "+1 block", "+2 blocks", "all 4 blocks"])
    ax.set_xlim(-0.45, 4.0)
    ax.set_ylabel("AUPRC (5 × 5 CV, pooled)")
    ax.grid(axis="x", visible=False)
    print(fs.save(fig, "fig_ablation_routes"))


if __name__ == "__main__":
    main()
