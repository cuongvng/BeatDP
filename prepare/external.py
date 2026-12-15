"""Convert the external validation sets into compact joblib files, lead II only.

Sources (see scripts/download_external.sh):
- georgia: Challenge 2021 copy (g*/E*.hea), SNOMED-CT codes in "# Dx:".
- chapman_shaoxing, ningbo: records listed in the Challenge 2021 directory
  listings, read from the ecg-arrhythmia 1.0.0 source database (same files).
- ptb-xl: PTB-XL 1.0.3 records500 with ptbxl_database.csv (SCP statements).

Positive class: PAC or SVPB (SNOMED 284470004 / 63593006; PTB-XL SCP "PAC" /
"SVPB", which the Challenge maps to those codes). Records whose lead II is
missing, unreadable, non-finite, flat (SD < 1e-3 mV) or shorter than 5 s are
kept in the file but flagged with an exclusion reason.

--check-labels compares the labels with a random sample of Challenge headers
fetched from PhysioNet (outputs/external/label_check.csv).

Usage:
    python -m prepare.external [--sets georgia ...]
    python -m prepare.external --check-labels
"""

from __future__ import annotations

import argparse
import ast
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import wfdb
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "data" / "external"
OUT = HERE.parent / "data" / "processed" / "external"
SETS = ("ptb-xl", "georgia", "chapman_shaoxing", "ningbo")
LABEL = {"ptb-xl": "PTB-XL", "georgia": "Georgia", "chapman_shaoxing": "Chapman-Shaoxing", "ningbo": "Ningbo"}
CHALLENGE = "https://physionet.org/files/challenge-2021/1.0.3/training"

PAC_CODES = {"284470004": "PAC", "63593006": "SVPB"}
# The Challenge maps PTB-XL "SVARR" (supraventricular arrhythmia) to 63593006 (SVPB);
# PTB-XL has no SVPB statement (label check, HR10869).
PTBXL_PAC = {"PAC": "284470004", "SVARR": "63593006"}
MIN_SECONDS = 5.0
FLAT_SD_MV = 1e-3


def challenge_ids(s):
    lines = (ROOT / "challenge_lists" / f"{s}.txt").read_text().split()
    return {Path(l).stem: l.split("/")[0] for l in lines if l.endswith(".hea")}


def comments_meta(comments):
    meta = {"dx": [], "age": np.nan, "sex": ""}
    for line in comments:
        k, _, v = line.strip().lstrip("#").partition(":")
        k, v = k.strip(), v.strip()
        if k == "Dx":
            meta["dx"] = [c.strip() for c in v.split(",") if c.strip()]
        elif k == "Age":
            try:
                meta["age"] = float(v)
            except ValueError:
                pass
        elif k == "Sex":
            meta["sex"] = v
    return meta


def record_list(s):
    """[(id, record path without suffix, meta)] for one set, in ID order."""
    if s == "ptb-xl":
        db = pd.read_csv(ROOT / "ptb-xl" / "ptbxl_database.csv")
        out = []
        for r in db.itertuples():
            scp = list(ast.literal_eval(r.scp_codes).keys())
            dx = [PTBXL_PAC.get(c, f"scp:{c}") for c in scp]
            out.append((f"HR{r.ecg_id:05d}", ROOT / "ptb-xl" / r.filename_hr,
                        {"dx": dx, "age": float(r.age), "sex": {0: "Male", 1: "Female"}.get(r.sex, "")}))
        return sorted(out, key=lambda t: t[0])
    if s == "georgia":
        heas = sorted((ROOT / "georgia").glob("g*/*.hea"))
        ids = challenge_ids("georgia")
        assert {h.stem for h in heas} == set(ids), "Georgia download incomplete"
        return [(h.stem, h.with_suffix(""), None) for h in heas]
    ids = challenge_ids(s)
    found = {p.stem: p.with_suffix("") for p in (ROOT / "ecg-arrhythmia" / "WFDBRecords").glob("*/*/*.hea")}
    missing = sorted(set(ids) - set(found))
    if missing:
        print(f"WARNING {s}: {len(missing)} Challenge records not in ecg-arrhythmia: {missing[:5]}")
    return [(i, found[i], None) for i in sorted(ids) if i in found]


def read_record(rid, path: Path, meta):
    row = {"id": rid, "fs": np.nan, "n": 0, "exclude": "", "error": ""}
    try:
        h = wfdb.rdheader(str(path))
        row.update(fs=float(h.fs), n=int(h.sig_len))
        row.update(meta if meta is not None else comments_meta(h.comments))
    except Exception as e:
        row.update(dx=[], age=np.nan, sex="", exclude="unreadable", error=f"header: {e}")
        return row
    if "II" not in h.sig_name:
        row["exclude"] = "no lead II"
        return row
    try:
        x = wfdb.rdrecord(str(path), channel_names=["II"]).p_signal[:, 0].astype(np.float32)
    except Exception as e:
        row.update(exclude="unreadable", error=f"signal: {e}")
        return row
    row["x"] = x
    if not np.isfinite(x).all():
        row["exclude"] = "non-finite lead II"
    elif len(x) / row["fs"] < MIN_SECONDS:
        row["exclude"] = "shorter than 5 s"
    elif x.std() < FLAT_SD_MV:
        row["exclude"] = "flat lead II"
    return row


def is_pac(dx):
    return int(any(c in PAC_CODES for c in dx))


def convert(s):
    recs = record_list(s)
    rows = Parallel(n_jobs=-1, batch_size=64)(delayed(read_record)(*r) for r in recs)
    y = np.array([is_pac(r["dx"]) for r in rows])
    ok = np.array([not r["exclude"] for r in rows])
    excl = Counter(r["exclude"] for r in rows if r["exclude"])
    codes = Counter(PAC_CODES[c] for r in rows for c in r["dx"] if c in PAC_CODES)
    dur = np.array([r["n"] / r["fs"] for r in rows if r["n"]])
    print(f"{LABEL[s]}: {len(rows)} records; fs {dict(Counter(r['fs'] for r in rows))}; "
          f"duration s min {dur.min():.1f} median {np.median(dur):.1f} max {dur.max():.1f}")
    print(f"  excluded {dict(excl)}; analysed {ok.sum()}, positive {int(y[ok].sum())} ({y[ok].mean():.2%}); "
          f"codes {dict(codes)}", flush=True)
    keep = ("id", "fs", "dx", "age", "sex", "exclude", "error")
    joblib.dump({"set": s, "label": LABEL[s], "rows": [{k: r.get(k) for k in keep} for r in rows],
                 "signals": [r.get("x") for r in rows], "y": y, "pac_codes": PAC_CODES},
                OUT / f"{s}_II.joblib")


def _get(url, tries=8):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.text
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(min(2 ** k, 60))


def check_labels(n_random=150, n_pos=50, seed=42):
    """Compare our positive flag with Challenge 2021 headers on a random sample."""
    rng = np.random.default_rng(seed)
    out = []
    for s in SETS:
        if s == "georgia":
            continue  # read from the Challenge headers themselves
        meta = {r["id"]: r["dx"] for r in joblib.load(OUT / f"{s}_II.joblib")["rows"] if not r["exclude"]}
        ch = challenge_ids(s)
        ids = [i for i in meta if i in ch]
        pos = [i for i in ids if is_pac(meta[i])]
        pick = set(rng.choice(ids, n_random, replace=False)) | set(rng.choice(pos, min(n_pos, len(pos)), replace=False))
        for i in sorted(pick):
            txt = _get(f"{CHALLENGE}/{s}/{ch[i]}/{i}.hea")
            dx_ch = comments_meta([l for l in txt.splitlines() if l.startswith("#")])["dx"]
            out.append({"set": s, "id": i, "ours": is_pac(meta[i]), "challenge": is_pac(dx_ch),
                        "same_codes": s == "ptb-xl" or sorted(meta[i]) == sorted(dx_ch)})
        d = pd.DataFrame([o for o in out if o["set"] == s])
        print(f"{LABEL[s]}: {len(d)} checked, positive flag agrees {int((d.ours == d.challenge).sum())}, "
              f"all codes identical {int(d.same_codes.sum())}", flush=True)
    path = HERE.parent / "outputs" / "external" / "label_check.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--check-labels", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.check_labels:
        check_labels()
        return
    for s in args.sets:
        convert(s)


if __name__ == "__main__":
    main()
