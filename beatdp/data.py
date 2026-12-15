"""Dataset conditions for the CPSC2018 PAC experiments (lead II).

- raw100_10s:  original 500 Hz records, first 10 s, resampled to 100 Hz.
               Comparable with published 100 Hz / 10 s results.
- raw250_10s:  first 10 s at 250 Hz (isolates the sampling-rate effect).
- raw250_full: full-length records (6-144 s) at 250 Hz (main analysis).
- raw100_full: full-length records at 100 Hz (same rate as the CNN and
               MiniRocket baselines).

All conditions share the same 6,877 records in the same order, so feature
sets can be compared with paired tests across conditions.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "processed" / "cpsc" / "cpsc2018_raw_II_V1.joblib"

CONDITIONS = ("raw100_10s", "raw250_10s", "raw250_full", "raw100_full")

# R-peak detector per sampling rate, chosen with experiments/qc_detectors.py:
# (method, internal detection rate). See outputs/qc/detector_benchmark.csv.
DETECTOR_BY_FS = {100: ("gqrs", 250), 250: ("gqrs", None)}


def load(condition: str, lead: str = "II"):
    """Returns (signals: list of 1-D float arrays, fs, y_all (n, 9), ids)."""
    raw = joblib.load(RAW)
    li = raw["leads"].index(lead)
    fs_in = raw["fs"]
    fs, dur = {"raw100_10s": (100, 10), "raw250_10s": (250, 10), "raw250_full": (250, None),
               "raw100_full": (100, None)}[condition]
    sigs = []
    for s in raw["signals"]:
        x = s[:, li].astype(float)
        if dur:
            x = x[: dur * fs_in]
        sigs.append(resample_poly(x, fs, fs_in))
    return sigs, fs, np.asarray(raw["y"]), list(raw["ids"])
