"""Causal refutation checks (inspired by DoWhy) and E-value sensitivity analysis.

* placebo treatment: permute the treatment indicator; refit nuisances; ATE should be ~0.
* negative-control outcome: a pre-decision outcome that cannot respond to treatment.
* subset refutation: refit on random subsets; the ATE should be stable.
* E-value (VanderWeele & Ding, 2017): minimum unmeasured-confounder association that would
  explain away the effect. For continuous outcomes we convert to a standardised effect
  d = ATE / sd(Y) and approximate RR = exp(0.91 d).
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from credit_policy_lab.modeling.nuisance import lgb_classifier, lgb_regressor


def _cross_fitted_nuisances(X: np.ndarray, y: np.ndarray, a: np.ndarray, seed: int, n_folds: int = 3):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    mu0 = np.zeros(len(y))
    mu1 = np.zeros(len(y))
    e = np.zeros(len(y))
    for k, (tr, va) in enumerate(kf.split(X)):
        m1 = lgb_regressor({"lgb": {"n_estimators": 200, "learning_rate": 0.08, "num_leaves": 31, "min_child_samples": 60, "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}}, seed + k)
        m0 = lgb_regressor({"lgb": {"n_estimators": 200, "learning_rate": 0.08, "num_leaves": 31, "min_child_samples": 60, "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}}, seed + 100 + k)
        pe = lgb_classifier({"lgb": {"n_estimators": 200, "learning_rate": 0.08, "num_leaves": 31, "min_child_samples": 60, "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}}, seed + 200 + k)
        m1.fit(X[tr][a[tr] == 1], y[tr][a[tr] == 1])
        m0.fit(X[tr][a[tr] == 0], y[tr][a[tr] == 0])
        pe.fit(X[tr], a[tr])
        # both potential-outcome models predict every validation row (arm models fitted on one arm only)
        mu1[va] = m1.predict(X[va])
        mu0[va] = m0.predict(X[va])
        e[va] = pe.predict_proba(X[va])[:, 1]
    return mu0, mu1, np.clip(e, 0.01, 0.99)


def aipw_from_scores(y: np.ndarray, a: np.ndarray, mu0: np.ndarray, mu1: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    psi = mu1 + a * (y - mu1) / e - mu0 - (1 - a) * (y - mu0) / (1 - e)
    return float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(psi)))


def refit_aipw(X, y, a, seed) -> tuple[float, float]:
    mu0, mu1, e = _cross_fitted_nuisances(X, y, a, seed)
    return aipw_from_scores(y, a, mu0, mu1, e)


def placebo_treatment(X, y, a, n_perm=20, seed=0, subsample=None, rng=None) -> list[float]:
    rng = rng or np.random.default_rng(seed)
    idx = np.arange(len(y))
    if subsample and subsample < len(y):
        idx = rng.choice(idx, subsample, replace=False)
    Xs, ys, as_ = X[idx], y[idx], a[idx]
    out = []
    for p in range(n_perm):
        ap = rng.permutation(as_)
        ate, _ = refit_aipw(Xs, ys, ap, seed + p)
        out.append(ate)
    return out


def subset_refutation(X, y, a, n_subsets=10, share=0.6, seed=0, rng=None) -> list[float]:
    rng = rng or np.random.default_rng(seed)
    out = []
    for s in range(n_subsets):
        idx = rng.choice(len(y), int(share * len(y)), replace=False)
        ate, _ = refit_aipw(X[idx], y[idx], a[idx], seed + 1000 + s)
        out.append(ate)
    return out


def e_value(rr: float) -> float:
    """E-value on the risk-ratio scale (handles protective effects by inversion)."""
    if rr < 1:
        rr = 1.0 / rr
    if rr <= 1.0:
        return 1.0
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def e_value_from_standardized(ate: float, sd_y: float) -> float:
    d = abs(ate) / sd_y
    rr = float(np.exp(0.91 * d))
    return e_value(rr)
