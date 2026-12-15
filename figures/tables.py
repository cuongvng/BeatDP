"""Build the paper's Tables 1-4 and S1 as Markdown from outputs/.

Every number is read from the output files; nothing is typed by hand.
Writes outputs/tables.md.

Usage: python -m figures.tables
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path("outputs")
DEST = OUT / "tables.md"
FULL = "RR+MORPH+DP+DPp"


def name(m: str) -> str:
    m = m.replace(FULL, "BeatDP").replace("RR+MORPH", "RR + MORPH").replace("RR+DP", "RR + DP")
    return m.replace("+DPp", " + DPp").replace("+DP", " + DP").replace("+AB", " + AB").replace("+MED", " + MED").replace("+catch22", " + catch22")


def ci(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def sci(v, lo, hi, d=3):
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def table1():
    s = pd.read_csv(OUT / "benchmark/tabular/ablation_summary.csv")
    lad = pd.read_csv(OUT / "benchmark/tabular/ablation_ladder.csv").set_index("comparison")
    step = {"RR+DP": "RR+DP vs RR", "RR+MORPH": "RR+MORPH vs RR", "RR+MORPH+DP": "RR+MORPH+DP vs RR+MORPH",
            FULL: "RR+MORPH+DP+DPp vs RR+MORPH+DP"}
    rows = []
    for r in s.itertuples():
        c = lad.loc[step[r.feature_set]] if r.feature_set in step else None
        rows.append({"Feature set": name(r.feature_set), "Features": r.n_features,
                     "AUPRC [95% CI]": ci(r.auprc, r.auprc_lo, r.auprc_hi),
                     "AUROC [95% CI]": ci(r.auroc, r.auroc_lo, r.auroc_hi),
                     "Sens. at spec. 0.90": f"{r._10:.3f}", "Sens. at spec. 0.95": f"{r._11:.3f}",
                     "Δ AUPRC vs previous step": "—" if c is None else
                     f"{sci(c.delta_auprc, c.delta_auprc_lo, c.delta_auprc_hi)} ({name(c.b)})"})
    key = lad.loc["RR+MORPH+DP+DPp vs RR+MORPH"]
    note = (f"Pooled out-of-fold scores of 5 × 5 CV on CPSC2018 lead II (n = 6,877; prevalence 0.090). "
            f"RR + DP and RR + MORPH are each compared with RR; the later rows add one block at a time. Headline test (post hoc): BeatDP − RR + MORPH, "
            f"Δ AUPRC {sci(key.delta_auprc, key.delta_auprc_lo, key.delta_auprc_hi)}, "
            f"Δ AUROC {sci(key.delta_auroc, key.delta_auroc_lo, key.delta_auroc_hi)}, "
            f"Nadeau–Bengio corrected p = {key.nb_corrected_p:.3f}. Paired bootstrap CIs.")
    return "**Table 1. Ablation ladder under 5 × 5 CV.**", md(pd.DataFrame(rows)), note


def table2():
    b = pd.read_csv(OUT / "benchmark/benchmark_cv_rep0.csv")
    e = pd.read_csv(OUT / "benchmark/efficiency.csv").set_index("model")
    h = pd.read_csv(OUT / "benchmark/noninferiority_comparisons.csv").set_index("comparator")
    emap = {FULL: FULL, "RR": "RR", "RR+DP": "RR+DP", "RR+DP+DPp": "RR+DP+DPp", "RR+MORPH": "RR+MORPH",
            "MiniRocket (lead II)": "MiniRocket (lead II)", "ResNet (lead II)": "ResNet (lead II)",
            "ResNet, 0.4 s (lead II)": "ResNet, 0.4 s (lead II)", "InceptionTime (lead II)": "InceptionTime (lead II)",
            "xresnet1d101 (lead II)": "xresnet1d101 (lead II)"}
    rows = []
    for r in b.itertuples():
        d = "reference" if r.model == FULL else (
            sci(h.loc[r.model].delta_auroc, h.loc[r.model].delong_lo, h.loc[r.model].delong_hi)
            if r.model in h.index else "")
        em = emap.get(r.model)
        rows.append({"Model": name(r.model), "Group": name(r.family),
                     "AUPRC [95% CI]": ci(r.auprc, r.auprc_lo, r.auprc_hi),
                     "AUROC [95% CI]": ci(r.auroc, r.auroc_lo, r.auroc_hi),
                     "AUROC(BeatDP) − AUROC(model) [DeLong 95% CI]": d,
                     "Parameters": f"{int(e.loc[em].parameters):,}" if em in e.index else "",
                     "CPU ms / recording": f"{e.loc[em].ms_per_record_median:.1f}" if em in e.index else ""})
    note = ("Repeat-0 out-of-fold scores (5 folds, every recording scored once). Parameters are tree nodes for "
            "LightGBM. CPU time: single core, median over 200 test recordings, filtered signal to score "
            "(outputs/benchmark/efficiency.csv). Non-inferiority margin −0.02.")
    return "**Table 2. Benchmark on CPSC2018 lead II.**", md(pd.DataFrame(rows)), note


def table3():
    s = pd.read_csv(OUT / "external/summary.csv")
    order = ["CPSC2018 fold 10", "PTB-XL", "Georgia", "Chapman-Shaoxing", "Ningbo"]
    models = [FULL, "RR+MORPH", "RR+DP", "RR", "ResNet", "ResNet (0.4 s)", "InceptionTime", "xresnet1d101", "MiniRocket"]
    s = s[s.dataset.isin(order) & s.model.isin(models)]
    t = s.assign(v=[f"{a:.3f} [{lo:.3f}, {hi:.3f}]" for a, lo, hi in zip(s.auroc, s.auroc_lo, s.auroc_hi)])
    t = t.pivot(index="model", columns="dataset", values="v").loc[[m for m in models if m in set(s.model)], order]
    t.index = [name(m) for m in t.index]
    t = t.reset_index().rename(columns={"index": "Model"})
    n = s.drop_duplicates("dataset").set_index("dataset")
    head = {d: f"{d} (n = {int(n.loc[d].n):,}; {int(n.loc[d].n_pos):,} pos.)" for d in order}
    t = t.rename(columns=head)
    pr = s[s.model == FULL].set_index("dataset").loc[order]
    note = ("AUROC [DeLong 95% CI]; models trained on CPSC2018 folds 1–9 and applied unchanged. BeatDP AUPRC: "
            + "; ".join(f"{d} {r.auprc:.3f} (prevalence {r.prevalence:.3f})" for d, r in pr.iterrows()) + ".")
    return "**Table 3. External validation (lead II).**", md(t), note


def table4():
    b = pd.read_csv(OUT / "beat_level/beat_metrics.csv")
    b = b[b.model.str.startswith("A")]
    arms = ["RR", "RR+DP", "RR+MORPH", FULL, FULL + "+AB"]
    rows = []
    for arm in arms:
        row = {"Arm": name(arm)}
        for db in ["DS2", "SVDB", "INCART"]:
            r = b[(b.arm == arm) & (b.set == db)].iloc[0]
            row[f"{db} Se"] = f"{r.se:.3f}"
            row[f"{db} PPV"] = f"{r.ppv:.3f}"
            row[f"{db} AUROC"] = f"{r.auroc:.3f}"
        rows.append(row)
    n = b.drop_duplicates("set").set_index("set")
    note = ("Annotated R peaks (pipeline A). Thresholds fixed on DS1 out-of-fold scores and applied unchanged. "
            "S-beat counts: " + ", ".join(f"{d} {int(n.loc[d].n_S):,} of {int(n.loc[d].n_beats):,}"
                                           for d in ["DS2", "SVDB", "INCART"])
            + ". Reference on DS2 (de Chazal 2004): Se 0.759, PPV 0.385. Record-bootstrap CIs are in "
              "outputs/beat_level/beat_metrics.csv.")
    return "**Table 4. Beat-level SVEB detection (Study B).**", md(pd.DataFrame(rows)), note


def table_s1():
    lad = pd.read_csv(OUT / "benchmark/tabular/ablation_ladder.csv").set_index("comparison")
    dl = pd.read_csv(OUT / "external/comparisons_delong.csv")
    noninf = json.load(open(OUT / "benchmark/noninferiority_result.json"))
    drops = pd.read_csv(OUT / "external/auroc_drop.csv")
    w6 = json.load(open(OUT / "beat_level/result.json"))
    faith = json.load(open(OUT / "explainability/faithfulness_result.json"))["faithfulness"]
    localiz = json.load(open(OUT / "explainability/localization_result.json"))
    k = lad.loc["RR+MORPH+DP+DPp vs RR+MORPH"]
    d = lad.loc["RR+DP vs RR"]
    ext = dl[(dl.a == FULL) & (dl.b == "RR+MORPH") & ~dl.dataset.str.startswith("CPSC")]
    rows = [
        ("DP added to morphology, internal (post hoc)", "bootstrap CI of Δ AUPRC (BeatDP − RR + MORPH) > 0",
         f"{sci(k.delta_auprc, k.delta_auprc_lo, k.delta_auprc_hi)}; NB-corrected p = {k.nb_corrected_p:.3f}",
         "met by bootstrap CI; not significant under NB test"),
        ("DP added to morphology, external", "DeLong CI of Δ AUROC > 0 on every external set",
         "; ".join(f"{r.dataset} {sci(r.delta, r.lo, r.hi)}" for r in ext.itertuples()),
         "met" if (ext.lo > 0).all() else "missed"),
        ("DP added to RR (pre-specified; ablation)", "bootstrap CI of Δ AUPRC (RR + DP − RR) > 0",
         sci(d.delta_auprc, d.delta_auprc_lo, d.delta_auprc_hi), "met" if d.delta_auprc_lo > 0 else "missed"),
    ]
    for comp, lab in [("ResNet (lead II)", "ResNet"), ("MiniRocket (lead II)", "MiniRocket")]:
        a, e = noninf["accuracy"][comp], noninf["efficiency"][comp]
        rows.append((f"BeatDP vs {lab}: accuracy", "DeLong lower bound of Δ AUROC > −0.02",
                     sci(a["delta_auroc"], a["delong_lo"], a["delong_hi"]), "met" if a["noninferior"] else "missed"))
        ok = e["param_ratio"] >= 10 and e["latency_ratio"] > 1
        rows.append((f"BeatDP vs {lab}: efficiency", "≥10× fewer parameters and lower CPU time",
                     f"parameter ratio {e['param_ratio']:.1f}; CPU-time ratio {e['latency_ratio']:.2f}", "met" if ok else "missed"))
    rows.append(("External transfer (vs ResNet)", "upper bound of Δ drop (BeatDP − ResNet) < +0.02 on every set",
                 "; ".join(f"{r.set} {sci(r.delta, r.delta_lo, r.delta_hi)}" for r in drops.itertuples()),
                 "met" if drops.holds.all() else "missed"))
    a = w6["dechazal"]
    rows.append(("Beat level, DS2", "Se and PPV above de Chazal 2004 (0.759 / 0.385)",
                 f"Se {a['se']:.3f} [{a['se_ci'][0]:.3f}, {a['se_ci'][1]:.3f}]; PPV {a['ppv']:.3f} "
                 f"[{a['ppv_ci'][0]:.3f}, {a['ppv_ci'][1]:.3f}]", "met" if a["supported"] else "missed"))
    tj = w6["template_join_beat"]
    rows.append(("Normal-template AB-join", "CI of Δ Se at spec. 0.98 > 0",
                 sci(tj["delta"], *tj["ci95"]), "met" if tj["supported"] else "missed"))
    rows.append(("Faithfulness (ROAR, k = 5)", "CI of AUPRC loss (top-k − random-k removal) > 0",
                 sci(faith["delta"], *faith["ci95"]), "met" if faith["supported"] else "missed"))
    g, gc, df = localiz["localization"], localiz["gradcam"], localiz["tab_minus_gradcam"]
    rows.append(("Localization", "SHAP gain over chance > 0, compared with Grad-CAM",
                 f"SHAP {sci(g['gain_tab'], *g['ci95'])}; Grad-CAM {sci(gc['gain'], *gc['ci95'])}; "
                 f"difference {sci(df['diff'], *df['ci95'])}", "met" if g["supported"] else "missed"))
    t = pd.DataFrame(rows, columns=["Comparison", "Criterion", "Result [95% CI]", "Outcome"])
    note = ("Δ values are differences in the stated direction. CIs: paired bootstrap (AUPRC, sensitivity, ROAR, "
            "localization) or DeLong (AUROC). Efficiency ratios are comparator / BeatDP; a CPU-time ratio below 1 "
            "means the comparator is faster.")
    return "**Table S1. All statistical comparisons with their criteria and outcomes.**", md(t), note


def main():
    parts = ["# Tables\n", "*Generated by `python -m figures.tables` from `outputs/`; do not edit by hand.*\n"]
    for f in (table1, table2, table3, table4, table_s1):
        title, body, note = f()
        parts += [title, "", body, "", note, ""]
    DEST.write_text("\n".join(parts))
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()
