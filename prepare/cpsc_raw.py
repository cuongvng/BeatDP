"""Convert the original CPSC2018 records (PhysioNet Challenge 2021 copy,
500 Hz, 6-60 s, WFDB .hea/.mat) into a compact joblib file.

Keeps leads II and V1 (the single-lead candidates) at native 500 Hz, the
record IDs and a 9-column multi-label matrix in the CPSC class order.
Labels come from the SNOMED-CT codes in each header's "# Dx:" line.

Download (public, CC BY 4.0): scripts/download_cpsc2018.sh, from
    https://physionet.org/files/challenge-2021/1.0.3/training/cpsc_2018/

Usage:
    python -m prepare.cpsc_raw   # -> data/processed/cpsc/cpsc2018_raw_II_V1.joblib
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import wfdb
from joblib import Parallel, delayed

from beatdp.evaluation import CLASSES

SNOMED = {
    "NORM": "426783006",  # sinus rhythm
    "AF": "164889003",
    "IAVB": "270492004",
    "LBBB": "164909002",
    "RBBB": "59118001",
    "PAC": "284470004",
    "VEB": "164884008",   # ventricular ectopics (PVC in CPSC)
    "STD": "429622005",
    "STE": "164931005",
}
LEADS = ("II", "V1")


def read_record(hea: Path):
    try:
        rec = wfdb.rdrecord(str(hea.with_suffix("")))
    except Exception as e:  # incomplete download or corrupt file
        return hea.stem, None, None, str(e)
    idx = [rec.sig_name.index(l) for l in LEADS]
    sig = rec.p_signal[:, idx].astype(np.float32)
    dx = []
    for line in rec.comments:
        if line.strip().startswith("Dx:"):
            dx = [c.strip() for c in line.split(":", 1)[1].split(",") if c.strip()]
    return hea.stem, rec.fs, sig, dx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/cpsc2018_raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/cpsc/cpsc2018_raw_II_V1.joblib"))
    args = ap.parse_args()

    heas = sorted(p for p in args.raw_dir.glob("g*/A*.hea") if p.with_suffix(".mat").exists())
    rows = Parallel(n_jobs=-1, batch_size=32)(delayed(read_record)(h) for h in heas)
    failed = [r[0] for r in rows if r[2] is None]
    if failed:
        print(f"WARNING: {len(failed)} unreadable records skipped: {failed[:10]}")
    rows = sorted((r for r in rows if r[2] is not None), key=lambda r: r[0])
    ids = [r[0] for r in rows]
    fs = {r[1] for r in rows}
    assert fs == {500}, fs
    signals = [r[2] for r in rows]
    y = np.array([[int(SNOMED[c] in r[3]) for c in CLASSES] for r in rows], dtype=int)
    other = Counter(c for r in rows for c in r[3] if c not in SNOMED.values())

    joblib.dump({"ids": ids, "fs": 500, "leads": LEADS, "signals": signals, "y": y,
                 "classes": CLASSES, "dx": [r[3] for r in rows]}, args.out)
    lengths = np.array([len(s) for s in signals]) / 500
    print(f"{len(ids)} records -> {args.out}")
    print("label counts:", dict(zip(CLASSES, y.sum(0).tolist())))
    print("records with no CPSC label:", int((y.sum(1) == 0).sum()), "| other codes:", dict(other))
    print(f"duration s: min {lengths.min():.1f}, median {np.median(lengths):.1f}, max {lengths.max():.1f}; "
          f"PAC records > 10 s: {int(((lengths > 10) & (y[:, CLASSES.index('PAC')] == 1)).sum())}"
          f" of {int(y[:, CLASSES.index('PAC')].sum())}")


if __name__ == "__main__":
    main()
