"""CUPED / ML-CUPED lab on the *real* point-in-time panel (warehouse train split).

A hypothetical RCT of a +5% spend treatment is simulated by re-randomising logged account-months and
adding the known effect; pre-period behaviour (3-month spend, utilisation, score, tenure) is used as
the control variate.

* **CUPED** (Deng, Xu, Kohavi & Walker, WSDM 2013): theta = Cov(Y, X_pre) / Var(X_pre);
  Y_cv = Y - theta * (X_pre - E[X_pre]). Theta is estimated on the pooled sample and reported with a
  bootstrap CI (theta is a random variable; treating it as fixed is a common audit finding).
* **ML-CUPED**: an out-of-fold LightGBM model predicts post-period spend from *all* pre-period
  features; the prediction is used as the covariate. More of the variance is explained than by a
  single spend lag, at the cost of model risk (cross-fitting keeps it unbiased).

Reported: variance reduction, minimum detectable effect (MDE) at 80% power / 5% significance, and
required per-arm sample size for a 3% relative lift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold

from credit_policy_lab.modeling.nuisance import lgb_regressor

PRE_FEATURES = ["spend_3m_avg", "spend_trend", "util_3m_avg", "pay_ratio_3m", "bureau_score", "tenure_months",
                "log_credit_limit", "dpd_months", "promo_months_6m", "cli_count_12m"]
Z_ALPHA, Z_BETA = norm.ppf(0.975), norm.ppf(0.8)


def mde(var: float, n_per_arm: int) -> float:
    return (Z_ALPHA + Z_BETA) * np.sqrt(2.0 * var / n_per_arm)


def n_required(var: float, effect: float) -> int:
    return int(np.ceil(2.0 * (Z_ALPHA + Z_BETA) ** 2 * var / effect**2))


def theta_ci(y: np.ndarray, x: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    def th(yy, xx):
        xx = xx - xx.mean()
        return float(np.mean((yy - yy.mean()) * xx) / np.mean(xx**2))

    est = th(y, x)
    boot = np.array([th(y[i], x[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, float(lo), float(hi)


def ml_cuped_prediction(X: np.ndarray, y: np.ndarray, seed: int, n_folds: int = 5, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or {"lgb": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 48, "min_child_samples": 60,
                          "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}}
    oof = np.zeros(len(y))
    for k, (tr, va) in enumerate(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X)):
        m = lgb_regressor(cfg, seed + k)
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return oof


def ml_cuped_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int,
                         cfg: dict | None = None) -> np.ndarray:
    """Fit ML-CUPED on one split, predict the held-out split (no leakage into the empirical MDE)."""
    cfg = cfg or {"lgb": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 48, "min_child_samples": 60,
                          "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}}
    m = lgb_regressor(cfg, seed)
    m.fit(X_tr, y_tr)
    return m.predict(X_te)


def run_cuped_lab(panel: pd.DataFrame, seed: int, n_boot: int = 200, n_max: int = 100_000) -> dict:
    rng = np.random.default_rng(seed)
    df = panel.sample(min(n_max, len(panel)), random_state=seed).reset_index(drop=True)
    n = len(df)
    t = rng.integers(0, 2, n)
    base = df["spend_next_30d"].to_numpy(float)
    y = base * (1 + 0.05 * t) + rng.normal(0, 0.02 * base.mean(), n)  # +5% treatment effect

    x = df["spend_3m_avg"].to_numpy(float)
    var_y = float(np.var(y))
    th, th_lo, th_hi = theta_ci(y, x, n_boot, rng)
    y_cv = y - th * (x - x.mean())
    var_cv = float(np.var(y_cv))
    x_hat = ml_cuped_prediction(df[PRE_FEATURES].to_numpy(float), y, seed)
    y_ml = y - (x_hat - x_hat.mean())
    var_ml = float(np.var(y_ml))
    # honest split for empirical MDE: half the sample to estimate theta/covariate, half to test
    h = n // 2
    th_h = np.cov(y[:h], x[:h])[0, 1] / np.var(x[:h])
    y_cv_h = y[h:] - th_h * (x[h:] - x[:h].mean())
    X_all = df[PRE_FEATURES].to_numpy(float)
    xh_te = ml_cuped_fit_predict(X_all[:h], y[:h], X_all[h:], seed + 1)
    y_ml_h = y[h:] - (xh_te - xh_te.mean())

    def empirical_mde(yy):
        """MDE from the held-out half (theta / covariate model fitted on the other half)."""
        return (Z_ALPHA + Z_BETA) * np.sqrt(4.0 * np.var(yy) / len(yy))

    target_effect = 0.03 * float(np.mean(base))
    rows = []
    for name, v, yy in (("Raw difference-in-means", var_y, y[h:]), ("CUPED (3-month spend)", var_cv, y_cv_h),
                        ("ML-CUPED (10 pre-period features)", var_ml, y_ml_h)):
        rows.append({
            "estimator": name,
            "var": v,
            "var_reduction_pct": 100 * (1 - v / var_y),
            "mde_at_100k_per_arm": mde(v, 100_000),
            "mde_at_10k_per_arm": mde(v, 10_000),
            "n_per_arm_for_3pct_lift": n_required(v, target_effect),
            "empirical_mde_heldout": empirical_mde(yy),
        })
    # MDE-vs-n curves
    ns = np.unique(np.geomspace(1_000, 1_000_000, 60).astype(int))
    curves = pd.DataFrame({"n_per_arm": ns})
    for name, v in (("raw", var_y), ("cuped", var_cv), ("ml_cuped", var_ml)):
        curves[name] = [mde(v, int(k)) for k in ns]
    # check: treatment effect estimated with CUPED on full sample vs true
    tau_true = 0.05 * float(np.mean(base))
    est_raw = float(y[t == 1].mean() - y[t == 0].mean())
    est_cv = float(y_cv[t == 1].mean() - y_cv[t == 0].mean())
    est_ml = float(y_ml[t == 1].mean() - y_ml[t == 0].mean())
    return {
        "n": n, "theta": th, "theta_ci": [th_lo, th_hi], "table": pd.DataFrame(rows).to_dict(orient="records"),
        "curves": curves, "tau_true": tau_true, "est_raw": est_raw, "est_cuped": est_cv, "est_ml_cuped": est_ml,
        "baseline_mean_spend": float(base.mean()),
    }
