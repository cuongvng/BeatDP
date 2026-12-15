"""Paired DeLong test for two correlated ROC AUCs (DeLong et al. 1988),
fast midrank algorithm of Sun & Xu (2014)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def _structural(y, scores):
    """scores: (k, n). Returns AUCs (k,), V10 (k, m), V01 (k, n_neg)."""
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r], ty[r] = _midrank(pos[r]), _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    return aucs, v01, v10


def delong_paired(y, s1, s2, alpha=0.05):
    """AUC(s1) - AUC(s2) with its DeLong SE, two-sided CI and p-value."""
    y = np.asarray(y).astype(int)
    aucs, v01, v10 = _structural(y, np.vstack([s1, s2]))
    m, n = v01.shape[1], v10.shape[1]
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    se = float(np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-300)))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "delta": float(diff), "se": se,
            "lo": float(diff - z * se), "hi": float(diff + z * se), "p": float(2 * stats.norm.sf(abs(diff) / se))}


def delong_ci(y, s, alpha=0.05):
    y = np.asarray(y).astype(int)
    aucs, v01, v10 = _structural(y, np.asarray(s)[None, :])
    m, n = v01.shape[1], v10.shape[1]
    se = float(np.sqrt(np.var(v01[0], ddof=1) / m + np.var(v10[0], ddof=1) / n))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(aucs[0]), float(aucs[0] - z * se), float(aucs[0] + z * se)
