"""Probability calibration diagnostics: Brier score, ECE, reliability curves, KS and Gini."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Equal-width-bin ECE: sum_b (n_b / N) * |acc_b - conf_b|."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append(
            {"bin": b, "bin_lo": bins[b], "bin_hi": bins[b + 1], "n": int(m.sum()), "mean_pred": float(p[m].mean()), "frac_pos": float(y[m].mean())}
        )
    return pd.DataFrame(rows)


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    order = np.argsort(p)
    y_sorted = y[order]
    n_pos, n_neg = y.sum(), (~y).sum()
    tpr = np.cumsum(y_sorted) / n_pos
    fpr = np.cumsum(~y_sorted) / n_neg
    # ascending scores: negatives accumulate first, so the KS gap is max(FPR - TPR)
    return float(np.max(fpr - tpr))


def gini(y: np.ndarray, p: np.ndarray) -> float:
    auc = roc_auc_score(y, p)
    return float(2 * auc - 1)


def risk_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    return {
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins),
        "ks": ks_statistic(y, p),
        "gini": gini(y, p),
        "auc": float(roc_auc_score(y, p)),
        "mean_pd": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }
