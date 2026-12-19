"""CATE estimators.

* ``dr_learner_scores``: doubly-robust (AIPW) pseudo-outcomes for E[Y_a - Y_hold | x].
* ``DRLearner``: honest two-way sample-split DR-Learner (Chernozhukov et al. 2018;
  Kennedy 2022) with per-unit confidence intervals  tau_hat ± 1.96 * |tau_1 - tau_2| / 2.
* ``fit_causal_forest``: econml ``CausalForestDML`` (Wager & Athey 2018) for comparison and
  inference on the forest CATE.
* ``fit_linear_dml``: econml ``LinearDML`` for the ATE on the semi-continuous spend outcome.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from econml.dml import CausalForestDML, LinearDML
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from credit_policy_lab.simulator.constants import A_HOLD, N_ACTIONS

EPS_PROP = 0.01  # propensity floor for orthogonal scores (documented; no-overlap rows are flagged)


def clip_propensity(e: np.ndarray, eps: float = EPS_PROP) -> np.ndarray:
    e = np.clip(e, eps, 1.0)
    return e / e.sum(axis=1, keepdims=True)


def dr_scores(y: np.ndarray, a: np.ndarray, mu: np.ndarray, e: np.ndarray, a_t: int, a_r: int = A_HOLD) -> np.ndarray:
    """psi_i = [mu_t + 1{A=t}(Y-mu_t)/e_t] - [mu_r + 1{A=r}(Y-mu_r)/e_r]."""
    e = clip_propensity(e)
    y_t = mu[:, a_t] + (a == a_t) * (y - mu[:, a_t]) / e[:, a_t]
    y_r = mu[:, a_r] + (a == a_r) * (y - mu[:, a_r]) / e[:, a_r]
    return y_t - y_r


def aipw_ate(y, a, mu, e, a_t, a_r=A_HOLD) -> tuple[float, float]:
    """ATE and standard error from doubly-robust scores."""
    psi = dr_scores(y, a, mu, e, a_t, a_r)
    return float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(psi)))


def _lgb_reg(seed: int, n_estimators: int = 300) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.06,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


@dataclass
class DRResult:
    cate: np.ndarray      # (n_eval, 3) tau for each action vs hold (hold = 0)
    cate_lo: np.ndarray   # (n_eval, 3) lower 95% CI
    cate_hi: np.ndarray   # (n_eval, 3) upper 95% CI
    models: list


def dr_learner(X_tr, psi_tr, X_ev, seed: int = 0, n_trees: int = 300, psi_clip: tuple[float, float] | None = (0.01, 0.99)) -> DRResult:
    """Honest two-fold DR-Learner on precomputed DR scores (one column per action vs hold).

    The DR pseudo-outcome has heavy tails (1/e weights and skewed spend outcomes), so each
    column is winsorised at ``psi_clip`` quantiles before the regression trees are fitted.
    The ATE is not taken from this model (AIPW is used for that), so winsorising only trades
    a little bias in extreme cells for a large reduction in CATE variance.
    """
    psi_tr = np.atleast_2d(psi_tr)
    if psi_tr.shape[0] != len(X_tr):
        psi_tr = psi_tr.T
    if psi_clip is not None:
        lo_q, hi_q = (np.quantile(psi_tr, psi_clip[0], axis=0), np.quantile(psi_tr, psi_clip[1], axis=0))
        psi_tr = np.clip(psi_tr, lo_q, hi_q)
    n, k = psi_tr.shape
    folds = list(KFold(n_splits=2, shuffle=True, random_state=seed).split(X_tr))
    cate_ev = np.zeros((len(X_ev), k))
    se = np.zeros((len(X_ev), k))
    models = []
    for col in range(k):
        preds = []
        for fi, (tr, _va) in enumerate(folds):
            m = _lgb_reg(seed + 100 * col + fi, n_trees)
            m.fit(X_tr[tr], psi_tr[tr, col])
            preds.append(m.predict(X_ev))
            models.append(m)
        p1, p2 = preds
        cate_ev[:, col] = (p1 + p2) / 2.0
        se[:, col] = np.abs(p1 - p2) / 2.0
    cate_ev[:, A_HOLD] = 0.0
    se[:, A_HOLD] = 0.0
    return DRResult(cate=cate_ev, cate_lo=cate_ev - 1.96 * se, cate_hi=cate_ev + 1.96 * se, models=models)


def build_psi_matrix(y, a, mu, e) -> np.ndarray:
    """(n, 3) DR scores for each action vs hold (hold column = 0)."""
    psi = np.zeros((len(y), N_ACTIONS))
    for a_t in range(1, N_ACTIONS):
        psi[:, a_t] = dr_scores(y, a, mu, e, a_t)
    return psi


def fit_causal_forest(X, a_bin, y, seed: int, n_estimators: int, min_samples_leaf: int, max_depth: int, subsample: float):
    est = CausalForestDML(
        model_y=lgb.LGBMRegressor(n_estimators=200, learning_rate=0.08, num_leaves=31, n_jobs=-1, random_state=seed, verbosity=-1),
        model_t=LogisticRegression(max_iter=500, C=1.0),
        discrete_treatment=True,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
        max_samples=subsample,
        n_jobs=-1,
        random_state=seed,
    )
    est.fit(y, a_bin, X=X, sample_weight=None)
    return est


def forest_point_ci(est, X, alpha: float = 0.05, chunk: int = 10_000):
    """Point CATE and (1-alpha) CI for every row of X, evaluated in chunks.

    econml's ``conf_int`` layout differs across versions and batch sizes, so each chunk is
    checked explicitly and normalised to ``(2, n)`` bounds.
    """
    X = np.asarray(X)
    n = len(X)
    tau = np.empty(n)
    lo = np.empty(n)
    hi = np.empty(n)
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        xb = X[sl]
        m = len(xb)
        tau[sl] = np.asarray(est.effect(xb)).reshape(-1)
        ci = np.asarray(est.effect_inference(xb).conf_int(alpha=alpha))
        if ci.shape == (2, m):
            lo[sl], hi[sl] = ci[0], ci[1]
        elif ci.shape == (m, 2):
            lo[sl], hi[sl] = ci[:, 0], ci[:, 1]
        else:
            se = np.asarray(est.effect_inference(xb).stderr).reshape(-1)
            z = float(stats.norm.ppf(1 - alpha / 2))
            lo[sl], hi[sl] = tau[sl] - z * se, tau[sl] + z * se
    return tau, lo, hi


def fit_linear_dml(X, a_bin, y, seed: int):
    est = LinearDML(
        model_y=lgb.LGBMRegressor(n_estimators=200, learning_rate=0.08, num_leaves=31, n_jobs=-1, random_state=seed, verbosity=-1),
        model_t=LogisticRegression(max_iter=500, C=1.0),
        discrete_treatment=True,
        fit_cate_intercept=True,
        cv=5,
        random_state=seed,
    )
    est.fit(y, a_bin, X=X)
    return est
