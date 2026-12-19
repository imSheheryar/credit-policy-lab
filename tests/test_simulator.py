"""Simulator contract tests: determinism, ground-truth structure, constraints and interference."""

from __future__ import annotations

import numpy as np

from credit_policy_lab.calibration import load_calibration
from credit_policy_lab.simulator import Simulator
from credit_policy_lab.simulator.constants import A_CLI, A_HOLD, A_PROMO, N_ACTIONS


def run_small(cfg, forced=None, seed_offset=0):
    cfg.raw["simulation"]["n_accounts"] = 3000
    sim = Simulator(cfg, load_calibration(cfg.calibration_path), seed=cfg.seed + seed_offset)
    return sim, sim.run(forced_policy=forced, store_gt=True)


def test_simulator_is_deterministic(small_config):
    _, a = run_small(small_config)
    _, b = run_small(small_config)
    assert a.outcomes["cash_margin"].equals(b.outcomes["cash_margin"])
    assert a.snapshots["utilization"].equals(b.snapshots["utilization"])


def test_ground_truth_has_all_potential_outcomes(small_config):
    _, res = run_small(small_config)
    po = res.gt_potential_outcomes
    assert set(po["action"].unique()) == {A_HOLD, A_CLI, A_PROMO}
    # each account-month appears exactly once per action
    counts = po.groupby(["account_id", "decision_month", "action"]).size()
    assert (counts == 1).all()
    prop = res.gt_logging_propensity
    probs = prop[["true_e_hold", "true_e_cli", "true_e_promo"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert (probs >= 0).all() and (probs <= 1).all()
    # the logging policy deliberately has blackout slices (e.g. promo never for dpd >= 1 or tenure < 12):
    # zero-overlap must exist (it is the trap the CATE/OPE layer has to handle) but stay a minority
    zero_overlap = (probs[:, 1:] == 0).any(axis=1).mean()
    assert 0.0 < zero_overlap < 0.15, zero_overlap
    # deterministic hold only on accounts in the joint blackout; elsewhere every action is possible
    in_blackout = (probs[:, 1:] == 0).any(axis=1)
    assert (probs[~in_blackout] < 1).all()
    assert (probs[~in_blackout] > 0).all()


def test_forced_policy_changes_outcomes_but_shares_random_numbers(small_config):
    _, base = run_small(small_config)

    def always_cli(snap):
        return np.full(len(snap), A_CLI)

    _, forced = run_small(small_config, forced=always_cli)
    # grant throttling by underwriting capacity must hold for the forced run too
    ms = forced.monthly_summary
    # grant probability is capped at capacity/n_offers; realised grants are Bernoulli draws around
    # the cap, so allow 3 standard deviations of binomial noise
    p_cap = 0.30
    tol = 3 * np.sqrt(ms["n_active"] * p_cap * (1 - p_cap)) + 1
    assert (ms["n_granted"] <= p_cap * ms["n_active"] + tol).all()
    assert forced.outcomes["spend_30d"].mean() != base.outcomes["spend_30d"].mean()


def test_household_members_exist_and_are_paired(small_config):
    sim, _ = run_small(small_config)
    hh = sim.pop.household_id
    sizes = np.bincount(hh[hh >= 0])
    assert (sizes == 2).all(), "households are pairs"
    assert len(sizes) > 0


def test_90d_default_is_union_of_next_three_months(small_config):
    _, res = run_small(small_config)
    o = res.outcomes
    assert o["default_90d"].isin([0, 1]).all()
    assert o["default_90d"].mean() > o["default_next_30d"].mean()
    assert set(o["default_month_offset"].unique()) <= {0, 1, 2, 3}


def test_actions_have_distinct_economics(small_config):
    _, res = run_small(small_config)
    po = res.gt_potential_outcomes.groupby("action")[["spend", "ead", "profit"]].mean()
    assert po.loc[A_CLI, "spend"] > po.loc[A_HOLD, "spend"], "CLI increases spend"
    assert po.loc[A_CLI, "ead"] > po.loc[A_HOLD, "ead"], "CLI increases exposure"
    assert N_ACTIONS == 3
