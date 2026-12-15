"""12-lead copy of the original CPSC2018 records at 100 Hz, full length, for
the signal-based baselines (CNNs, MiniRocket) and the 12-lead models.

Same records and order as data/processed/cpsc/cpsc2018_raw_II_V1.joblib.
Resampling: polyphase 500 -> 100 Hz (scipy resample_poly, built-in
anti-aliasing).

Usage: python -m prepare.cpsc_12lead   # -> data/processed/cpsc/cpsc2018_12lead_100hz.joblib
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import wfdb
from joblib import Parallel, delayed
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE.parent / "data" / "cpsc2018_raw"
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS_OUT = 100


def read_12lead(path: Path, fs_out: int = FS_OUT) -> np.ndarray:
    rec = wfdb.rdrecord(str(path))
    names = [n.upper() for n in rec.sig_name]
    idx = [names.index(l.upper()) for l in LEADS]
    sig = rec.p_signal[:, idx].astype(float)
    return resample_poly(sig, fs_out, rec.fs, axis=0).astype(np.float32)


def record_paths(ids):
    hea = {p.stem: p.with_suffix("") for p in RAW_DIR.glob("g*/*.hea")}
    return [hea[i] for i in ids]


def main():
    ref = joblib.load(HERE.parent / "data" / "processed" / "cpsc" / "cpsc2018_raw_II_V1.joblib")
    ids = list(ref["ids"])
    sigs = Parallel(n_jobs=-1, batch_size=32)(delayed(read_12lead)(p) for p in record_paths(ids))
    # Sanity check: lead II matches the II/V1 file after the same resampling.
    k = 0
    ii = resample_poly(ref["signals"][k][:, 0].astype(float), FS_OUT, 500)
    assert np.allclose(ii, sigs[k][:, 1], atol=1e-3), "lead order mismatch"
    out = HERE.parent / "data" / "processed" / "cpsc" / "cpsc2018_12lead_100hz.joblib"
    joblib.dump({"ids": ids, "fs": FS_OUT, "leads": LEADS, "signals": sigs, "y": ref["y"],
                 "classes": ref["classes"]}, out)
    print(f"{len(ids)} records, {sum(len(s) for s in sigs) / FS_OUT / 3600:.1f} h -> {out}")


if __name__ == "__main__":
    main()
