"""Historical (observational) logging policy.

Risk and marketing teams historically over-indexed CLI offers on low-utilization,
bureau-screened customers and promo offers on mid-utilization revolvers. Two *hard blackout
rules* create genuine positivity violations (zero overlap):

* CLI is never offered when utilization > 0.75 and bureau score < 600 (risk blackout),
  or when the account is delinquent;
* promo APR is never offered to delinquent accounts or accounts younger than 12 months.

No causal model can learn these regions from observational data; the pipeline must detect
them through the overlap diagnostics and abstain.
"""

from __future__ import annotations

import numpy as np


def logging_logits(score: np.ndarray, util: np.ndarray, tenure: np.ndarray, dpd: np.ndarray) -> np.ndarray:
    l_cli = -1.6 + 0.012 * (score - 650) + 1.6 * (0.5 - util) + 0.2 * (tenure > 36)
    l_promo = (
        -3.2
        + 0.9 * ((util > 0.2) & (util < 0.8))
        + 0.006 * (score - 650)
        - 0.4 * (util > 0.9)
        + 0.35 * (tenure > 12)
        + 0.3 * (util < 0.1)
    )
    mask_cli = ((util > 0.75) & (score < 600)) | (dpd >= 1)
    mask_promo = (dpd >= 1) | (tenure < 12)
    l_cli = np.where(mask_cli, -np.inf, l_cli)
    l_promo = np.where(mask_promo, -np.inf, l_promo)
    return np.stack([np.zeros_like(l_cli), l_cli, l_promo], axis=1)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.nanmax(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logging_probs(score, util, tenure, dpd) -> np.ndarray:
    return softmax(logging_logits(score, util, tenure, dpd))
