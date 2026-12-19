"""Unit tests for the policy layer: OPE estimators, LP feasibility, guardrails, policy tree, PSI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_policy_lab.modeling.data import FEATURES, MODEL_FEATURES
from credit_policy_lab.policy.guardrails import guardrail_masks, psi
from credit_policy_lab.policy.ope import evaluate_policy, importance_weights, one_hot
from credit_policy_lab.policy.optimizer import (
    incremental_expected_loss,
    loss_budget_per_month,
    optimize_allocation,
    optimize_allocation_dual,
    optimize_allocation_linprog,
)
from credit_policy_lab.policy.tree import DRPolicyTree


@pytest.fixture(scope="module")
def bandit():
    rng = np.random.default_rng(7)
    n = 40_000
    x = rng.normal(size=n)
    # behaviour policy: softmax over 3 actions with an x-dependent tilt
    logits = np.column_stack([0.5 * x, -0.4 * x + 0.3, 0.1 * x - 0.5])
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    e /= e.sum(axis=1, keepdims=True)
    u = rng.random(n)
    a = (u[:, None] > np.cumsum(e, axis=1)).sum(axis=1)
    mu = np.column_stack([10 + 0 * x, 12 + 2 * x, 9 - x])
    y = mu[np.arange(n), a] + rng.normal(0, 4, n)
    return {"x": x, "e": e, "a": a, "mu": mu, "y": y}


def test_dr_estimate_recovers_policy_value(bandit):
    pi = np.zeros((len(bandit["y"]), 3))
    pi[:, 1] = 1.0  # always CLI
    res = evaluate_policy(bandit["y"], bandit["a"], bandit["e"], pi, bandit["mu"], n_boot=50)
    true_value = 12.0
    se = (res.dr_ci[1] - res.dr_ci[0]) / 3.92
    assert abs(res.dr - true_value) < 4 * se
    assert res.dr_ci[0] <= true_value <= res.dr_ci[1]


def test_snis_matches_ipw_and_weights_bounded(bandit):
    pi = one_hot(np.full(len(bandit["y"]), 1))  # deterministic "always CLI"
    res = evaluate_policy(bandit["y"], bandit["a"], bandit["e"], pi, bandit["mu"], n_boot=20, clip=10.0)
    assert res.w_max <= 10.0
    assert res.ess_ratio <= 1.0
    assert np.isfinite(res.ipw) and np.isfinite(res.snis)
    w = importance_weights(pi, bandit["e"], bandit["a"], clip=10.0, trim_q=None)
    assert np.all(w <= 10.0)
    # target == behaviour policy: importance weights are ~1 and SNIS recovers the logged mean
    pi_e = bandit["e"]
    res_e = evaluate_policy(bandit["y"], bandit["a"], bandit["e"], pi_e, bandit["mu"], n_boot=5)
    assert abs(res_e.snis - bandit["y"].mean()) < 1e-6


def test_model_features_exclude_time_index():
    assert "decision_month" in FEATURES
    assert "decision_month" not in MODEL_FEATURES


def _alloc_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "decision_month": np.repeat([9, 10], n // 2),
        "statement_balance": rng.uniform(0, 5e4, n),
        "spend_30d": rng.uniform(0, 2e4, n),
    })
    pd_hat = rng.uniform(0.001, 0.05, n)
    values = np.column_stack([np.zeros(n), rng.uniform(-2, 4, n), rng.uniform(-1, 1, n)])
    d_el = incremental_expected_loss(df, pd_hat, np.zeros((n, 3)), 0.85)
    budget = loss_budget_per_month(df, pd_hat, 0.85, 0.022)
    return df, values, d_el, budget


def test_lp_allocation_is_feasible_and_beats_hold():
    df, values, d_el, budget = _alloc_data()
    alloc = optimize_allocation(df, values, d_el, np.ones((len(df), 3), bool), budget, 0.12, capacity_share=0.3)
    assert alloc.rounded_objective >= 0.0  # hold fallback has zero value
    assert alloc.rounded_objective <= alloc.lp_objective + 1e-6  # rounding cannot beat the relaxation
    for m, idx in df.groupby("decision_month").indices.items():
        a = alloc.action[idx]
        assert (a == 2).mean() <= 0.12 + 1e-9
        assert (a != 0).mean() <= 0.30 + 1e-9
        assert np.maximum(d_el[idx, a], 0).sum() <= budget[m] + 1e-6


def test_lp_respects_margin_floor():
    df, values, d_el, budget = _alloc_data(seed=1)
    values[:, 1] = -1.0
    values[:, 2] = -0.5
    alloc = optimize_allocation(df, values, d_el, np.ones((len(df), 3), bool), budget, 0.12, capacity_share=0.3)
    assert (alloc.action == 0).all()


def test_dual_solver_matches_linprog_and_stays_feasible():
    df, values, d_el, budget = _alloc_data(n=4000, seed=2)
    elig = np.ones((len(df), 3), bool)
    lp = optimize_allocation_linprog(df, values, d_el, elig, budget, 0.12, capacity_share=0.3)
    du = optimize_allocation_dual(df, values, d_el, elig, budget, 0.12, capacity_share=0.3)
    assert du.lp_objective <= lp.lp_objective * 1.01  # dual value is a valid upper bound
    assert du.rounded_objective >= lp.rounded_objective * 0.97  # same-quality integer solution
    assert du.duality_gap < 0.02
    for m, idx in df.groupby("decision_month").indices.items():
        a = du.action[idx]
        assert (a == 2).mean() <= 0.12 + 1e-9
        assert (a != 0).mean() <= 0.30 + 1e-9
        assert np.maximum(d_el[idx, a], 0).sum() <= budget[m] + 1e-6


def test_guardrails_trigger_all_rules():
    n = 1000
    df = pd.DataFrame({"decision_month": np.repeat([9, 10], 500)})
    e = np.full((n, 3), 1 / 3)
    e[:100, 1] = 0.001  # no overlap for CLI
    cate_lo = np.full((n, 3), 1.0)
    cate_lo[:, 0] = 0.0
    cate_lo[100:200, 2] = -0.1  # promo CI crosses zero
    pd_hat = np.full(n, 0.02)
    pd_hat[200:250] = 0.5  # risk ceiling
    elig, reasons = guardrail_masks(df, e, cate_lo, pd_hat, 0.02, 0.15, frozen_months={10})
    assert not elig[:100, 1].any()
    assert not elig[100:200, 2].any()
    assert not elig[200:250, 1:].any()
    assert not elig[500:, 1:].any()  # drift freeze on month 10
    assert elig[300:400, 1].all()
    assert reasons["abstain_drift"].sum() == 500


def test_psi_zero_for_same_distribution_positive_for_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(size=5000)
    assert psi(base, rng.normal(size=5000)) < 0.02
    assert psi(base, rng.normal(1.0, 1, size=5000)) > 0.2


def test_policy_tree_finds_value_splitting(bandit):
    x = bandit["x"]
    psi_scores = np.column_stack([np.zeros(len(x)), 2 * x, np.where(x < -1, 1.0, -1.0)])
    tree = DRPolicyTree(["x"], max_depth=2, min_leaf=500).fit(x[:, None], psi_scores)
    pred = tree.predict_action(x[:, None])
    assert (pred[x > 0] == 1).mean() > 0.9  # CLI for x > 0
    assert (pred[x < -1] == 2).mean() > 0.5  # promo for very negative x
    assert tree.dr_value(x[:, None], psi_scores) > psi_scores[:, 0].mean()


def test_aipw_negative_control_removes_confounding_bias():
    """Regression test: AIPW must predict BOTH potential outcomes for every row.

    Treatment is assigned by a strong confounder (x0). Under the null outcome (no treatment
    effect) a correct AIPW is ~0 even though treated/control means differ by several units.
    """
    from credit_policy_lab.modeling.refutation import refit_aipw

    rng = np.random.default_rng(3)
    n = 20_000
    X = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-2.5 * X[:, 0]))
    a = (rng.random(n) < p).astype(int)
    y_null = 2.0 + 3.0 * X[:, 0] + rng.normal(size=n)  # pre-treatment outcome, no effect
    naive = y_null[a == 1].mean() - y_null[a == 0].mean()
    ate, se = refit_aipw(X, y_null, a, seed=0)
    assert naive > 3.0  # confounding is large
    assert abs(ate) < 0.25 and abs(ate) < 4 * se

    y = y_null + 1.5 * a  # true ATE = 1.5
    ate, se = refit_aipw(X, y, a, seed=1)
    assert abs(ate - 1.5) < 0.2


def test_ope_relative_to_hold_baseline(bandit):
    y, a, e, mu = bandit["y"], bandit["a"], bandit["e"], bandit["mu"]
    hold = one_hot(np.zeros(len(a), dtype=int))
    res = evaluate_policy(y, a, e, hold.copy(), mu, n_boot=50, seed=0, baseline_pi=hold)
    assert abs(res.dr) < 1e-9 and res.ipw_ci[0] <= 0 <= res.ipw_ci[1]
    # random target policy: DR value must equal E_pi[mu] - E_hold[mu] + E[(w_pi - w_hold)(y - mu_logged)]
    rng = np.random.default_rng(0)
    pi = one_hot(rng.integers(0, 3, len(a)))
    r = evaluate_policy(y, a, e, pi, mu, n_boot=20, seed=0, baseline_pi=hold)
    w_pi = importance_weights(pi, e, a)
    w_h = importance_weights(hold, e, a)
    dr_manual = ((pi * mu).sum(1) - mu[:, 0] + (w_pi - w_h) * (y - mu[np.arange(len(a)), a])).mean()
    assert abs(r.dr - dr_manual) < 1e-9


def test_drift_monitor_rolling_reference_flags_only_shocks():
    """Slow drift (utilisation trending) must not alert; a one-cycle macro shock must."""
    from credit_policy_lab.policy.guardrails import DRIFT_FEATURES, drift_months

    rng = np.random.default_rng(0)
    n = 4000

    def month(m: int) -> pd.DataFrame:
        shift = -60.0 if m >= 4 else 0.0  # persistent macro shock starting in cycle 4
        return pd.DataFrame({
            "decision_month": m,
            "bureau_score": rng.normal(620 + shift - 2.0 * m, 60, n),  # slow trend + shock
            "utilization": np.clip(rng.beta(2, 8, n) * (1 + 0.05 * m), 0, 1.5),  # slow trend
            "credit_limit": rng.lognormal(10.5, 0.6, n),
            "spend_30d": rng.lognormal(7, 0.8, n),
            "dpd_months": (rng.random(n) < 0.03).astype(float),
            "tenure_months": rng.uniform(6, 120, n) + m,
        })[DRIFT_FEATURES + ["decision_month"]]

    train = month(0)  # training window precedes every scored cycle
    hist = None
    scored = pd.concat([month(m) for m in (1, 2, 3, 4, 5)])
    out = drift_months(train, scored, alert=0.2, warn=0.1, history=hist).set_index("decision_month")
    assert out.loc[4, "status"] == "alert"
    assert (out.loc[[1, 2, 3, 5], "status"] != "alert").all()
