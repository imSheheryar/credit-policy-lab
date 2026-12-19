"""First-stage (nuisance) models with cross-fitting.

* PD model: LightGBM classifier on 90-day default, isotonic-recalibrated out-of-fold.
* Propensity model: LightGBM multiclass on the logged action (3 classes).
* Outcome models mu_a(x): LightGBM per action and outcome (risk-adjusted profit, spend, default).

All nuisance predictions used inside orthogonal scores are out-of-fold, so a row never
sees a model that was trained on it (Chernozhukov et al., 2018).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

from credit_policy_lab.modeling.calibration import expected_calibration_error, risk_metrics
from credit_policy_lab.simulator.constants import N_ACTIONS


def _lgb_common(cfg: dict, seed: int) -> dict:
    p = cfg["lgb"]
    return dict(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"],
        min_child_samples=p["min_child_samples"],
        subsample=p["subsample"],
        subsample_freq=p["subsample_freq"],
        colsample_bytree=p["colsample_bytree"],
        reg_lambda=p["reg_lambda"],
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def lgb_regressor(cfg: dict, seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**_lgb_common(cfg, seed))


def lgb_classifier(cfg: dict, seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(objective="binary", **_lgb_common(cfg, seed))


def lgb_multiclass(cfg: dict, seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(objective="multiclass", num_class=N_ACTIONS, **_lgb_common(cfg, seed))


def cross_fit(
    factory: Callable[[int], object],
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    seed: int,
    X_eval: np.ndarray | None = None,
    predict_proba: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, object]:
    """Return (out-of-fold predictions on X, full-model predictions on X_eval, full model)."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    for k, (tr, va) in enumerate(kf.split(X)):
        model = factory(seed + k)
        model.fit(X[tr], y[tr])
        oof[va] = model.predict_proba(X[va])[:, 1] if predict_proba else model.predict(X[va])
    full = factory(seed + 999)
    full.fit(X, y)
    eval_pred = None
    if X_eval is not None:
        eval_pred = full.predict_proba(X_eval)[:, 1] if predict_proba else full.predict(X_eval)
    return oof, eval_pred, full


@dataclass
class NuisanceResult:
    pd_train_oof: np.ndarray
    pd_test: np.ndarray
    pd_metrics: dict
    e_train: np.ndarray          # (n, 3) cross-fitted propensities
    e_test: np.ndarray
    e_metrics: dict
    mu_train: dict[str, np.ndarray]  # (n, 3) per target, cross-fitted for treated rows
    mu_test: dict[str, np.ndarray]
    models: dict


def fit_pd(X_tr, y_tr, X_te, y_te, cfg, seed) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray, object, object]:
    raw_oof, raw_te, model = cross_fit(lambda s: lgb_classifier(cfg, s), X_tr, y_tr, cfg["n_folds"], seed, X_te, predict_proba=True)
    assert raw_te is not None
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=0.99)
    iso.fit(raw_oof, y_tr)
    pd_oof = iso.predict(raw_oof)
    pd_te = iso.predict(raw_te)
    metrics = {
        "raw_train": risk_metrics(y_tr, raw_oof),
        "calibrated_train": risk_metrics(y_tr, pd_oof),
        "raw_test": risk_metrics(y_te, raw_te),
        "calibrated_test": risk_metrics(y_te, pd_te),
    }
    return pd_oof, pd_te, metrics, raw_oof, raw_te, iso, model


def fit_propensity(a_tr, X_tr, a_te, X_te, cfg, seed) -> tuple[np.ndarray, np.ndarray, dict, object]:
    kf = KFold(n_splits=cfg["n_folds"], shuffle=True, random_state=seed + 1)
    e_tr = np.zeros((len(X_tr), N_ACTIONS))
    for k, (tr, va) in enumerate(kf.split(X_tr)):
        model = lgb_multiclass(cfg, seed + k)
        model.fit(X_tr[tr], a_tr[tr])
        e_tr[va] = model.predict_proba(X_tr[va])
    full = lgb_multiclass(cfg, seed + 999)
    full.fit(X_tr, a_tr)
    e_te = full.predict_proba(X_te)
    ece = {}
    for a in range(N_ACTIONS):
        yb = (a_tr == a).astype(float)
        ece[int(a)] = {
            "ece": expected_calibration_error(yb, e_tr[:, a]),
            "mean_e": float(e_tr[:, a].mean()),
            "observed_rate": float(yb.mean()),
        }
    return e_tr, e_te, {"ece_by_action": ece}, full


def fit_outcome_models(
    X_tr, a_tr, X_te, a_te, targets_tr: dict[str, np.ndarray], targets_te: dict[str, np.ndarray], cfg, seed
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    mu_tr_all: dict[str, np.ndarray] = {}
    mu_te_all: dict[str, np.ndarray] = {}
    models: dict = {}
    for tname, y_tr in targets_tr.items():
        mu_tr = np.zeros((len(X_tr), N_ACTIONS))
        mu_te = np.zeros((len(X_te), N_ACTIONS))
        models[tname] = {}
        for a in range(N_ACTIONS):
            idx = np.flatnonzero(a_tr == a)
            Xa, ya = X_tr[idx], y_tr[idx]
            kf = KFold(n_splits=cfg["n_folds"], shuffle=True, random_state=seed + 10 * a + 1)
            for k, (tr, va) in enumerate(kf.split(Xa)):
                mdl = lgb_regressor(cfg, seed + 10 * a + k)
                mdl.fit(Xa[tr], ya[tr])
                mu_tr[idx[va], a] = mdl.predict(Xa[va])
            full = lgb_regressor(cfg, seed + 10 * a + 999)
            full.fit(Xa, ya)
            models[tname][a] = full
            mu_te[:, a] = full.predict(X_te)
            # rows not treated with a: full model (out-of-sample by construction)
            not_a = np.flatnonzero(a_tr != a)
            mu_tr[not_a, a] = full.predict(X_tr[not_a])
        mu_tr_all[tname] = mu_tr
        mu_te_all[tname] = mu_te
    return mu_tr_all, mu_te_all, models
