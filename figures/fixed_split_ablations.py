"""Figures for the fixed-split, subgroup and DP-design analyses (img/, PDF + PNG).

Same colour rule as figures.rr_dp: RR dark grey, RR+DP blue, RR+DP+DPp
orange; ablation variants are drawn in dark grey against the RR + DP
reference line so no new categorical colours are introduced.

Usage: python -m figures.fixed_split_ablations --dataset raw250_full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from beatdp import figstyle as fs
from figures.rr_dp import COLOR, COND_LABEL, LABEL

import matplotlib.pyplot as plt  # noqa: E402  (style applied by make_figures import)

ABL_LABEL = {
    "RR": "RR timing only",
    "RR+DPp": "R-anchored P region (R−250 to R−50 ms)",
    "RR+DPPw": "P-anchored, P wave (P ± 60 ms)",
    "RR+DPPqrs": "P-anchored, P to QRS end (280 ms)",
    "RR+DPPst": "P-anchored, P to ST end (510 ms)",
    "RR+MP": "Sliding-window MP instead of DP",
    "RR+DP+MP": "Sliding-window MP added to DP",
    "RR+DPmin": "MinDP only",
    "RR+DPmean": "MeanDP only",
    "RR+DPmax": "MaxDP only",
    "RR+AB": "Template: training normal beats",
    "RR+MED": "Template: record's median beat",
    "RR+AB+MED": "Template: both",
    "RR+DPraw": "Non-normalized DP",
}
FAMILY_ORDER = ["Anchor and window", "Classic matrix profile", "DP statistic", "Template", "Normalization",
                "Reference"]


def fig_ablations(abl_dir: Path, dataset: str, name: str):
    c = pd.read_csv(abl_dir / "comparisons_vs_rr_dp.csv")
    s = pd.read_csv(abl_dir / "summary.csv").set_index("feature_set")
    c = c[c.b == "RR+DP"].copy()
    c["fo"] = c.family.map(FAMILY_ORDER.index)
    c = c.sort_values(["fo"], kind="stable")
    rows, ticks, labels, heads = [], [], [], []
    y = 0
    for fam, g in c.groupby("fo", sort=True):
        fam_name = FAMILY_ORDER[fam]
        heads.append((y, fam_name if fam_name != "Reference" else "Baseline"))
        y -= 1
        for r in g.itertuples():
            rows.append((y, r))
            ticks.append(y)
            labels.append(ABL_LABEL[r.a])
            y -= 1
        y -= 0.4
    fig, ax = plt.subplots(figsize=(fs.DOUBLE_COL * 0.72, 0.21 * (len(rows) + len(heads)) + 0.8))
    for yy, r in rows:
        col = COLOR["RR"] if r.a == "RR" else fs.TEXT_2
        ax.plot([r.delta_auprc_lo, r.delta_auprc_hi], [yy, yy], color=col, lw=1.5, solid_capstyle="round")
        ax.plot(r.delta_auprc, yy, "o", color=col, ms=5, mec="white", mew=1)
    ax.axvline(0, color=COLOR["RR+DP"], lw=1.2, zorder=0)
    ref = s.loc["RR+DP"]
    ax.text(-0.003, ticks[0] + 1.35, f"RR + DP reference (AUPRC {ref.auprc:.3f})", color=fs.TEXT, fontsize=7,
            ha="right", va="center")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    for yy, h in heads:
        ax.text(-0.01, yy, h, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                fontweight="bold", color=fs.TEXT)
    # AUPRC of each arm, right margin
    for yy, r in rows:
        ax.text(1.01, yy, f"{s.loc[r.a, 'auprc']:.3f}", transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=6.5, color=fs.TEXT_2)
    ax.text(1.01, ticks[0] + 1.35, "AUPRC", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=6.5, color=fs.TEXT_2)
    ax.set_ylim(min(ticks) - 0.8, ticks[0] + 1.9)
    ax.set_xlabel(f"Difference in AUPRC vs RR + DP (95% bootstrap CI) · {COND_LABEL[dataset]}")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return fs.save(fig, name)


def fig_icbeb(fs_dir: Path, dataset: str, name: str):
    sc = pd.read_csv(fs_dir / "icbeb_split_test_scores.csv")
    res = pd.read_csv(fs_dir / "icbeb_split_test.csv")
    y = sc.y.to_numpy()
    fig, ax = plt.subplots(figsize=(fs.SINGLE_COL, 3.5))
    for arm in ("RR", "RR+DP", "RR+DP+DPp"):
        p, r, _ = precision_recall_curve(y, sc[arm])
        row = res[res.feature_set == arm].iloc[0]
        ax.step(r, p, where="post", color=COLOR[arm], lw=1.3,
                label=f"{LABEL[arm]} (AUPRC {row.auprc:.2f} [{row.auprc_lo:.2f}, {row.auprc_hi:.2f}])")
        for rule, mk in (("spec0.90 on validation", "o"), ("max F1 on validation", "s")):
            op = res[(res.feature_set == arm) & (res.threshold_rule == rule)].iloc[0]
            ax.plot(op.sensitivity, op.ppv, mk, color=COLOR[arm], ms=5.5, mec="white", mew=1, zorder=5)
    ax.plot([], [], "o", color=fs.TEXT_2, ms=5, label="Threshold: specificity 0.90 on fold 9")
    ax.plot([], [], "s", color=fs.TEXT_2, ms=5, label="Threshold: max F1 on fold 9")
    ax.axhline(y.mean(), color=fs.NEUTRAL, lw=0.8, ls="--")
    ax.text(0.99, y.mean() + 0.015, f"prevalence {y.mean():.3f}", ha="right", va="bottom", color=fs.TEXT_2,
            fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (sensitivity), test fold 10")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title(f"Fixed split, train folds 1–8 · {COND_LABEL[dataset]} · n={len(y)}, {int(y.sum())} PAC",
                 loc="left", fontsize=7)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=6.5)
    return fs.save(fig, name)


def fig_subgroups(fs_dir: Path, dataset: str, name: str):
    d = pd.read_csv(fs_dir / "pac_subgroup_sensitivity_spec090.csv")
    groups = list(dict.fromkeys(d.group))
    arms = ("RR", "RR+DP", "RR+DP+DPp")
    fig, ax = plt.subplots(figsize=(fs.SINGLE_COL, 0.3 * len(groups) + 0.8))
    yy = np.arange(len(groups))[::-1].astype(float)
    for arm, dy in zip(arms, (0.22, 0, -0.22)):
        g = d[d.feature_set == arm].set_index("group").loc[groups]
        ax.errorbar(g.sensitivity, yy + dy, xerr=[g.sensitivity - g.lo, g.hi - g.sensitivity], fmt="o",
                    color=COLOR[arm], ms=4.5, mec="white", mew=0.8, elinewidth=1.2, capsize=0, label=LABEL[arm])
    n = d.drop_duplicates("group").set_index("group").loc[groups, "n"]
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{g.replace('VEB', 'PVC')} (n={k})" for g, k in zip(groups, n)])
    ax.axhline(yy[2] - 0.5, color=fs.GRID, lw=0.8)
    ax.set_xlim(0.4, 1)
    ax.set_xlabel(f"Sensitivity at specificity 0.90 (95% CI) · {COND_LABEL[dataset]}")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=6.5, handletextpad=0.2,
              columnspacing=0.8)
    return fs.save(fig, name)


def fig_p_detection(name: str, dataset="raw250_full"):
    from beatdp import data as pac_data
    from beatdp import evaluation as ev
    from beatdp.features import P_WINDOWS, bandpass, detect_p_peaks, detect_r_peaks
    qc = pd.read_csv(Path("outputs/dp_ablations") / dataset / "p_detection_by_class.csv")
    extra = pd.read_csv(Path("outputs/dp_ablations") / dataset / "features_ablation.csv")
    signals, fsr, y_all, ids = pac_data.load(dataset)
    y_all = np.asarray(y_all)
    det = pac_data.DETECTOR_BY_FS[fsr]
    oof = pd.read_csv(Path("outputs/rr_dp") / dataset / "features.csv")
    # Example: isolated PAC record with exactly one premature beat, P found on every beat, shortest such record.
    m = ((y_all[:, ev.PAC] == 1) & (y_all.sum(1) == 1) & (oof.rr_n_premature == 1) & (extra.qc_p_found_frac == 1))
    i = int(oof.loc[m, "duration_s"].idxmin())
    f = bandpass(signals[i], fsr)
    r = detect_r_peaks(f, fsr, det)
    p = detect_p_peaks(f, r, fsr)
    rr = np.diff(r) / fsr
    k_prem = int(np.argmin(rr / np.median(rr))) + 1
    lo = max(0, r[max(k_prem - 2, 0)] - int(0.4 * fsr))
    hi = min(len(f), r[min(k_prem + 2, len(r) - 1)] + int(0.6 * fsr))
    t = np.arange(lo, hi) / fsr

    fig, axes = plt.subplots(1, 2, figsize=(fs.DOUBLE_COL, 2.0), gridspec_kw={"width_ratios": [1.9, 1]})
    ax = axes[0]
    s0, e0 = P_WINDOWS["dpPst"]
    for k, pk in enumerate(p):
        if pk >= 0 and lo <= pk < hi:
            ax.axvspan((pk + s0 * fsr) / fsr, (pk + e0 * fsr) / fsr, color=COLOR["RR+DP"],
                       alpha=0.22 if k == k_prem else 0.08, lw=0)
    ax.plot(t, f[lo:hi], color=fs.NEUTRAL_DARK, lw=0.8)
    rin = r[(r >= lo) & (r < hi)]
    pin = p[(p >= lo) & (p < hi)]
    ax.plot(rin / fsr, f[rin], "v", color=fs.TEXT, ms=4, label="R peak (GQRS)")
    ax.plot(pin / fsr, f[pin], "o", ms=4.5, mfc="none", mec=COLOR["RR+DP"], mew=1.1, label="P peak")
    ax.annotate("premature beat", (r[k_prem] / fsr, f[r[k_prem]]), xytext=(0, 9), textcoords="offset points",
                fontsize=7, color=fs.TEXT, va="bottom", ha="center")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_xlabel("Time (s), lead II")
    ax.set_title(f"a  P-anchored windows, P to ST end (shaded) · record {ids[i]}", loc="left")
    seg = f[lo:hi]
    ax.set_ylim(seg.min() * 1.1, seg.max() * 1.75)
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.04))

    ax = axes[1]
    q = qc.copy()
    q["cls"] = q["class"].replace({"VEB": "PVC", "NORM": "Normal"})
    q = q.sort_values("p_found_median")
    yy = np.arange(len(q))
    cols = [COLOR["RR+DP"] if c == "PAC" else fs.NEUTRAL_DARK for c in q["class"]]
    ax.hlines(yy, 0, q.p_found_median, color=cols, lw=1.5)
    ax.scatter(q.p_found_median, yy, color=cols, s=18, zorder=3, edgecolor="white", linewidth=0.8)
    for y_, v in zip(yy, q.p_found_median):
        ax.text(v + 0.02, y_, f"{v:.2f}", va="center", fontsize=6.5, color=fs.TEXT_2)
    ax.set_yticks(yy)
    ax.set_yticklabels(q.cls)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("Median share of beats with a P peak")
    ax.set_title("b  P-peak detection by class", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2)
    return fs.save(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="raw250_full")
    args = ap.parse_args()
    ds = args.dataset
    fs_dir, abl_dir = Path("outputs/fixed_split") / ds, Path("outputs/dp_ablations") / ds
    out = []
    if (abl_dir / "comparisons_vs_rr_dp.csv").exists():
        out.append(fig_ablations(abl_dir, ds, f"fig_dp_ablations_{ds}"))
        if ds == "raw250_full":
            out.append(fig_p_detection("supp_p_wave_detection"))
    if (fs_dir / "icbeb_split_test.csv").exists():
        out.append(fig_icbeb(fs_dir, ds, f"fig_icbeb_fixed_split_{ds}"))
        out.append(fig_subgroups(fs_dir, ds, f"fig_pac_subgroup_sensitivity_{ds}"))
    print("\n".join(map(str, out)))


if __name__ == "__main__":
    main()
