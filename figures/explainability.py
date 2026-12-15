"""Explainability figure (img/, PDF + PNG).

fig_explainability:
  (a) ROAR: pooled OOF AUPRC after removing the top-k SHAP features vs k random
      features; (b) localization gain (share of positive attribution on
      annotated S beats minus chance) for BeatDP SHAP and ResNet Grad-CAM, per
      database; (c) a representative strip (median BeatDP gain among held-out
      DS2 strips flagged by both models) with both explanations and the
      annotated S beats.
Colours: BeatDP SHAP blue (slot 1), Grad-CAM orange (slot 2), references neutral.

Usage: python -m figures.explainability   # after experiments.xai_faithfulness and experiments.xai_localization
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from beatdp import figstyle as fs
from beatdp import data as pac_data
from beatdp.features import bandpass, extract_record
from experiments.beat_features import FS
from experiments.beat_features import load as load_record
from experiments.xai_localization import beat_intervals, cam_beat_mass, shap_beat_mass
from experiments.xai_faithfulness import fit, shap_values
from experiments.xai_localization import STRIP, GradCAM, support

import matplotlib.pyplot as plt  # noqa: E402

fs.apply()
OUT = Path("outputs/explainability")
DET = pac_data.DETECTOR_BY_FS[250]


DB = {"DS1": "mitdb", "DS2": "mitdb", "SVDB": "svdb", "INCART": "incartdb"}


def strip_shap(db, rec, a, models, cols):
    """Per-beat SHAP mass, beat R positions and annotated S times for one strip."""
    x, pos, cls, _ = load_record(db, rec)
    sig = x[a:a + STRIP]
    feats = extract_record(sig, FS, DET)
    r, sup = support(sig, cols)
    sv = shap_values(models, np.array([[feats[k] for k in cols]], float))[0]
    m = shap_beat_mass(sv, sup, cols, len(r))
    s_pos = pos[(pos >= a) & (pos < a + STRIP) & (cls == "S")] - a
    return sig, r, m, s_pos


def s_beat_weights(r, m, s_pos):
    """Normalised SHAP weight (m / max m) of the detected beat nearest each annotated S beat."""
    w = m / m.max() if m.max() > 0 else m
    return np.array([w[np.abs(r - p).argmin()] for p in s_pos])


def example_strip(R, models, cols, override=None):
    """Held-out (DS2) strip flagged by both models with median BeatDP localization gain.
    `override` = (group, record, start) forces a specific strip (used for previews)."""
    if override:
        g, rec, a = override
        row = R[(R.group == g) & (R.record == rec) & (R.start == a)].iloc[0]
    else:
        f = R[(R.p_tab >= 0.0647) & (R.p_cnn >= 0.1818) & (R.group == "DS2")].dropna()
        row = f.iloc[(f.gain_tab - f.gain_tab.median()).abs().argsort().iloc[0]]
    return DB[row.group], str(row.record), int(row.start), row


def main(override=None, title="median BeatDP localization", out="fig_explainability"):
    roar = pd.read_csv(OUT / "roar.csv")
    summ = pd.read_csv(OUT / "localization_summary.csv")
    R = pd.read_csv(OUT / "localization_strips.csv", dtype={"record": str})
    fig = plt.figure(figsize=(fs.DOUBLE_COL, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])

    ax = fig.add_subplot(gs[0, 0])
    ax.axhline(roar.auprc_full.iloc[0], color=fs.NEUTRAL, lw=0.8, ls="--")
    full = roar.auprc_full.iloc[0]
    span = full - roar.auprc_top_removed.min()
    ax.set_ylim(roar.auprc_top_removed.min() - 0.35 * span, full + 0.12 * span)
    ax.text(roar.k.max(), full + 0.03 * span, "no feature removed", ha="right", va="bottom", fontsize=6,
            color=fs.NEUTRAL_DARK)
    ax.plot(roar.k, roar.auprc_random_removed, "o-", color=fs.NEUTRAL_DARK, ms=3, lw=1, label="random k removed")
    ax.plot(roar.k, roar.auprc_top_removed, "o-", color=fs.SERIES[0], ms=3, lw=1, label="top-k SHAP removed")
    p = roar[roar.primary].iloc[0]
    ax.annotate(f"Δ(k=5) = {p.delta:.3f}\n[{p.lo:.3f}, {p.hi:.3f}]", (p.k, p.auprc_top_removed),
                xytext=(25, -22), textcoords="offset points", fontsize=6, va="top", arrowprops=dict(arrowstyle="-", color=fs.NEUTRAL, lw=0.6))
    ax.set(xlabel="Features removed and retrained (k)", ylabel="AUPRC (CPSC2018, OOF)")
    ax.set_title("a  Faithfulness (ROAR)", loc="left")
    ax.legend(loc="lower left", fontsize=6, frameon=False)

    ax = fig.add_subplot(gs[0, 1])
    sets = ["all strips (primary)", "DS1", "DS2", "SVDB", "INCART"]
    labels = ["All", "MIT-BIH\nDS1", "MIT-BIH\nDS2", "SVDB", "INCART"]
    x = np.arange(len(sets))
    for off, (col, c, lab) in zip((-0.18, 0.18), (("gain_tab", fs.SERIES[0], "BeatDP SHAP"),
                                                   ("gain_cnn", fs.SERIES[1], "ResNet Grad-CAM"))):
        s = summ.set_index("subset").loc[sets]
        ax.bar(x + off, s[col], 0.34, color=c, label=lab)
        ax.errorbar(x + off, s[col], yerr=[s[col] - s[f"{col}_lo"], s[f"{col}_hi"] - s[col]], fmt="none",
                    ecolor=fs.TEXT, elinewidth=0.7)
    ax.axhline(0, color=fs.NEUTRAL_DARK, lw=0.7)
    ax.set(xticks=x, ylabel="Share on S beats − chance", ylim=(-0.07, 0.42))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_title("b  Localization on annotated S beats", loc="left")
    ax.legend(loc="upper center", ncol=2, fontsize=6, frameon=False)

    # (c) example
    f = pd.read_csv("outputs/rr_dp/raw250_full/features.csv")
    mo = pd.read_csv("outputs/benchmark/tabular/features_tabular.csv")
    f = pd.concat([f, mo[[c for c in mo.columns if c.startswith("mo_")]]], axis=1)
    cols = [c for p in ("rr_", "mo_", "dp_", "dpp_") for c in f.columns if c.startswith(p)]  # BeatDP
    o = pd.read_csv("outputs/rr_dp/raw250_full/oof_scores.csv")
    folds = pd.read_csv("data/processed/cpsc/icbeb_folds.csv").strat_fold.to_numpy()
    tr = np.flatnonzero(folds <= 8)
    models = fit(f[cols].to_numpy(float)[tr], o.y.to_numpy()[tr])
    db, rec, a, row = example_strip(R, models, cols, override)
    sig, r, m_shap, s_pos = strip_shap(db, rec, a, models, cols)
    print(f"example: {db} {rec} start {a} n_S {int(row.n_S)} m_tab {row.m_tab:.3f} m_cnn {row.m_cnn:.3f} "
          f"chance {row.chance:.3f} S weights {np.round(s_beat_weights(r, m_shap, s_pos), 2)}")
    cam, _ = GradCAM("cpu")(sig)
    m_cam = cam_beat_mass(cam, r, len(sig))
    filt = bandpass(sig, FS)
    t = np.arange(len(sig)) / FS
    s_t = s_pos / FS
    lo, hi = beat_intervals(r, len(sig))
    for k, (m, c, lab) in enumerate(((m_shap, fs.SERIES[0], "BeatDP SHAP"), (m_cam, fs.SERIES[1], "ResNet Grad-CAM"))):
        ax = fig.add_subplot(gs[1, :]) if k == 0 else ax
        base = -1.6 * k
        w = m / m.max() if m.max() > 0 else m
        for l_, h_, v in zip(lo, hi, w):
            if v > 0.02:
                ax.fill_between([l_ / FS, h_ / FS], base - 0.75, base + 0.75, color=c, alpha=0.5 * v, lw=0)
        ax.plot(t, filt / max(np.abs(filt).max(), 1e-6) * 0.7 + base, color=fs.TEXT, lw=0.5)
        ax.text(-0.3, base, lab, ha="right", va="center", fontsize=6.5, color=c)
    for st in s_t:
        ax.plot(st, 0.95, marker="v", color=fs.NEUTRAL_DARK, ms=4)
    ax.text(0.1, 1.05, "▼ annotated S beat", ha="left", fontsize=6, color=fs.NEUTRAL_DARK)
    ax.set(xlim=(0, 30), ylim=(-2.5, 1.2), yticks=[], xlabel="Time (s)")
    ax.spines["left"].set_visible(False)
    name = {"mitdb": "MIT-BIH", "svdb": "SVDB", "incartdb": "INCART"}[db]
    ax.set_title(f"c  Example strip ({name} record {rec}, {title})", loc="left")
    fig.tight_layout()
    fs.save(fig, out)


# Panel c shows a fixed strip (MIT-BIH 100, DS2, from sample 45000), chosen by the authors.
EXAMPLE = ("DS2", "100", 45000)

if __name__ == "__main__":
    main(override=EXAMPLE, title="held-out DS2")
