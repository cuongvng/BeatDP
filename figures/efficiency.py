"""Efficiency figure (img/, PDF + PNG).

supp_efficiency:
  (a) arithmetic per recording (median of 200 fixed-split test recordings,
      log scale). BeatDP = band-pass filter (two passes of a 6th-order IIR,
      14 multiply-adds per sample each) + DP and DPp joins (k^2 m each) +
      MORPH (one pass over each beat window, k x 175) + tree
      traversal (300 trees x 4 comparisons); R detection is excluded because
      the reference GQRS implementation is not counted in operations.
      MiniRocket = upper bound (see experiments.efficiency); CNNs = conv/linear MACs.
  (b) single-core latency per 10-s strip, BeatDP split by stage; RR+DP shown as ablation.
  (c) beat-anchored join vs STUMPY sliding self-join, time per recording vs
      recording length.
Colours: BeatDP blue (slot 1); sliding MP orange (slot 2); comparators neutral.

Usage: python -m figures.efficiency   # after experiments.efficiency
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from beatdp import figstyle as fs

import matplotlib.pyplot as plt  # noqa: E402

fs.apply()
OUT = Path("outputs/efficiency")
FULL, OURS = "RR+MORPH+DP+DPp", "BeatDP"
SHORT = {"MiniRocket (lead II)": "MiniRocket", "ResNet (lead II)": "ResNet", "ResNet, 0.4 s (lead II)": "ResNet (0.4 s)",
         "InceptionTime (lead II)": "InceptionTime", "xresnet1d101 (lead II)": "xresnet1d101"}


def main():
    res = json.loads((OUT / "result.json").read_text())
    jc = pd.read_csv(OUT / "join_costs.csv")
    lat = pd.read_csv(OUT / "latency_10s_strip.csv")
    ops = pd.read_csv(OUT / "ops_per_record.csv")

    # BeatDP: filter + DP and DPp joins + MORPH (about one pass over each beat window) + trees
    ours = (2 * 14 * jc.n_samples + jc.ops_beatdp_joins + jc.k_beats * 175 + 300 * 4).median()
    names = [OURS] + list(SHORT.values())
    vals = [ours] + [ops[k].median() for k in SHORT]

    fig, ax = plt.subplots(1, 3, figsize=(fs.DOUBLE_COL, 2.4), gridspec_kw={"width_ratios": [1, 1.15, 1]})

    a = ax[0]
    y = np.arange(len(names))
    a.barh(y, vals, color=[fs.SERIES[0]] + [fs.NEUTRAL] * (len(vals) - 1), height=0.6)
    a.set_xscale("log")
    a.set_yticks(y, names)
    a.invert_yaxis()
    a.set_xlabel("Arithmetic ops per recording")
    for yi, v in zip(y, vals):
        a.text(v * 1.4, yi, f"{v:.0e}".replace("e+0", "e"), va="center", fontsize=6.5, color=fs.TEXT)
    a.set_xlim(1e4, 1e12)
    a.set_title("a  Arithmetic (R detection excluded)", loc="left")

    b = ax[1]
    r = lat[lat.model == FULL].iloc[0]
    stages = [("ms_filter_median", "filter"), ("ms_r_detect_median", "R detection"),
              ("ms_features_median", "features"), ("ms_classifier_median", "classifier")]
    shades = [fs.NEUTRAL, fs.SERIES[0], fs.NEUTRAL_DARK, fs.TEXT]
    left = 0.0
    for (col, lab), c in zip(stages, shades):
        b.barh(0, r[col], left=left, color=c, height=0.6, label=lab)
        left += r[col]
    others = lat[lat.model != FULL]
    yy = np.arange(1, len(others) + 1)
    b.barh(yy, others.ms_per_strip_median, color=fs.NEUTRAL, height=0.6)
    b.set_yticks(np.r_[0, yy], [OURS] + [SHORT.get(m, m) for m in others.model])
    b.invert_yaxis()
    b.set_xscale("log")
    b.set_xlim(0.8, 2000)
    b.set_xlabel("ms per 10-s strip (1 core)")
    for yi, v in zip(np.r_[0, yy], np.r_[left, others.ms_per_strip_median]):
        lab = f"{v:.1f}" if yi else f"{v:.1f} (R detection {r.ms_r_detect_median:.1f})"
        b.text(v * 1.15, yi, lab, va="center", fontsize=6.5, color=fs.TEXT)
    b.set_title("b  Latency", loc="left")

    c = ax[2]
    c.scatter(jc.dur_s, jc.ms_sliding_stump, s=7, color=fs.SERIES[1], alpha=0.7, lw=0,
              label="Sliding self-join (STUMPY)")
    c.scatter(jc.dur_s, jc.ms_dp_join, s=7, color=fs.SERIES[0], alpha=0.7, lw=0,
              label="Beat-anchored join")
    c.set_yscale("log")
    c.set_xlabel("Recording length (s)")
    c.set_ylabel("ms per recording")
    c.legend(loc="center right", bbox_to_anchor=(1.0, 0.38), fontsize=6, frameon=False, handletextpad=0.2)
    c.text(0.03, 0.97, f"median ratio {res['join_time_ratio_median']:.0f}×", transform=c.transAxes,
           va="top", fontsize=6.5, color=fs.TEXT)
    c.set_title("c  Join cost", loc="left")

    fig.tight_layout()
    fs.save(fig, "supp_efficiency")


if __name__ == "__main__":
    main()
