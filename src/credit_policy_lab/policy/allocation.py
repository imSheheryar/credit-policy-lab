"""Decision functions shared by offline evaluation and the deployable policy.

Every candidate policy is a pure function of a score table (propensities, CATEs, PD, balances), so
the *exact* same logic is used (a) offline for off-policy evaluation on the logged test panel and
(b) online inside counterfactual simulator runs through :class:`AllocationPolicy`. This removes the
classic "offline metric != online policy" skew.
"""

from __future__ import annotations

from collections.abc import Callable

import joblib
import numpy as np
import pandas as pd

from credit_policy_lab.features.runtime import FeatureBuilder
from credit_policy_lab.modeling.data import MODEL_FEATURES
from credit_policy_lab.policy.guardrails import DRIFT_FEATURES, guardrail_masks, psi
from credit_policy_lab.policy.optimizer import (
    incremental_expected_loss,
    loss_budget_per_month,
    optimize_allocation,
)
from credit_policy_lab.policy.tree import node_dict_leaf_prediction
from credit_policy_lab.simulator.constants import A_CLI, A_HOLD, A_PROMO, N_ACTIONS

PolicyFn = Callable[[pd.DataFrame, dict], np.ndarray]


def heuristic_action(df: pd.DataFrame) -> np.ndarray:
    """Traditional credit-team scorecard (the policy a bank would run without causal ML)."""
    score = df["bureau_score"].to_numpy()
    util = df["utilization"].to_numpy()
    tenure = df["tenure_months"].to_numpy()
    dpd = df["dpd_months"].to_numpy()
    spend_ratio = df["spend_to_limit"].to_numpy()
    a = np.full(len(df), A_HOLD, dtype=int)
    cli = (score >= 690) & (util <= 0.35) & (dpd == 0) & (spend_ratio >= 0.08)
    promo = (score >= 720) & (util <= 0.12) & (tenure >= 24) & (dpd == 0) & ~cli
    a[cli] = A_CLI
    a[promo] = A_PROMO
    return a


def greedy_action(values: np.ndarray, eligible: np.ndarray | None = None) -> np.ndarray:
    vals = values.copy()
    vals[:, 0] = 0.0
    if eligible is not None:
        vals = np.where(eligible, vals, -np.inf)
        vals[:, 0] = 0.0
    return vals.argmax(axis=1)


def tree_action(tree_dict: dict, X: np.ndarray) -> np.ndarray:
    return node_dict_leaf_prediction(tree_dict, X, MODEL_FEATURES)


def lp_action(df: pd.DataFrame, sc: dict, eligible: np.ndarray, loss_cap: float, promo_share: float,
              use_pessimistic: bool, lgd: float, capacity_share: float | None = None) -> tuple[np.ndarray, dict]:
    values = sc["cate_lo"] if use_pessimistic else sc["cate"]
    values = values.copy()
    values[:, 0] = 0.0
    d_el = incremental_expected_loss(df, sc["pd_hat"], sc["cate_default"], lgd)
    budget = loss_budget_per_month(df, sc["pd_hat"], lgd, loss_cap)
    alloc = optimize_allocation(df, values, d_el, eligible, budget, promo_share, capacity_share=capacity_share)
    diag = {"lp_objective": alloc.lp_objective, "rounded_objective": alloc.rounded_objective,
            "binding": alloc.binding, "n_cli": int((alloc.action == A_CLI).sum()), "n_promo": int((alloc.action == A_PROMO).sum())}
    return alloc.action, diag


def scoreboard_truth_value(df: pd.DataFrame, pi: np.ndarray, profit_cols=("profit_0", "profit_1", "profit_2")) -> float:
    """Model-based true policy value per account (no interference): E_pi[Y(a)]."""
    p = np.stack([df[c].to_numpy(float) for c in profit_cols], axis=1)
    return float((pi * p).sum(axis=1).mean())


class AllocationPolicy:
    """Deployable policy: runtime features -> nuisances -> CATEs -> guardrails -> allocation.

    ``variant`` in {"heuristic", "greedy", "tree", "lp", "lp_guard"}.
    """

    def __init__(
        self,
        models_path,
        accounts: pd.DataFrame,
        train_features: pd.DataFrame,
        variant: str = "lp_guard",
        tree_dict: dict | None = None,
        loss_cap: float = 0.022,
        promo_share: float = 0.12,
        lgd: float = 0.85,
        guard_cfg: dict | None = None,
        psi_alert: float = 0.2,
        capacity_share: float | None = None,
        use_drift_freeze: bool = True,
        log: bool = False,
    ):
        b = joblib.load(models_path)
        self.pd_model, self.pd_iso = b["pd_model"], b["pd_iso"]
        self.prop_model = b["propensity_model"]
        self.mu_models = b["mu_models"]
        self.dr_profit = b["dr_profit_models"]
        self.dr_default = b["dr_default_models"]
        self.fb = FeatureBuilder(accounts)
        self.variant = variant
        self.tree_dict = tree_dict
        self.loss_cap = loss_cap
        self.promo_share = promo_share
        self.lgd = lgd
        self.guard = guard_cfg or {"min_propensity": 0.02, "max_pd_risk": 0.15}
        self.psi_alert = psi_alert
        self.capacity_share = capacity_share
        self.use_drift_freeze = use_drift_freeze
        self.log = log
        self.history: list[pd.DataFrame] = []
        # drift reference: previous cycle's features (month-over-month PSI); training window before that
        self.ref: dict[str, np.ndarray] = {f: train_features[f].to_numpy() for f in DRIFT_FEATURES}

    # ------------------------------------------------------------------ scoring
    def _dr_predict(self, models: list, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cate = np.zeros((len(X), N_ACTIONS))
        se = np.zeros((len(X), N_ACTIONS))
        for a in range(N_ACTIONS):
            p1 = models[2 * a].predict(X)
            p2 = models[2 * a + 1].predict(X)
            cate[:, a] = (p1 + p2) / 2.0
            se[:, a] = np.abs(p1 - p2) / 2.0
        cate[:, 0] = 0.0
        se[:, 0] = 0.0
        return cate, se

    def scores(self, feats: pd.DataFrame) -> dict:
        X = feats[MODEL_FEATURES].to_numpy(float)
        e = self.prop_model.predict_proba(X)
        pd_hat = self.pd_iso.predict(self.pd_model.predict_proba(X)[:, 1])
        cate, se = self._dr_predict(self.dr_profit, X)
        cate_default, _ = self._dr_predict(self.dr_default, X)
        return {"e": e, "pd_hat": pd_hat, "cate": cate, "cate_lo": cate - 1.96 * se, "cate_hi": cate + 1.96 * se,
                "cate_default": cate_default, "X": X}

    # ------------------------------------------------------------------ decision
    def decide(self, snap: pd.DataFrame) -> pd.DataFrame:
        feats = self.fb.update(snap)
        sc = self.scores(feats)
        n = len(feats)
        eligible = np.ones((n, N_ACTIONS), dtype=bool)
        frozen: set[int] = set()
        if self.variant == "lp_guard":
            m = int(snap["snapshot_month"].iloc[0]) + 1
            cur_psi = max(psi(self.ref[f], feats[f]) for f in self.ref)
            if self.use_drift_freeze and cur_psi > self.psi_alert:
                frozen = {m}
            eligible, reasons = guardrail_masks(
                feats, sc["e"], sc["cate_lo"], sc["pd_hat"], self.guard["min_propensity"], self.guard["max_pd_risk"],
                frozen_months=frozen,
            )
            self.ref = {f: feats[f].to_numpy() for f in DRIFT_FEATURES}
            self.last_psi = cur_psi
        if self.variant == "heuristic":
            action = heuristic_action(feats)
        elif self.variant == "greedy":
            action = greedy_action(sc["cate"])
        elif self.variant == "tree":
            action = tree_action(self.tree_dict, sc["X"])
        elif self.variant == "lp":
            action, _ = lp_action(feats, sc, eligible, self.loss_cap, self.promo_share, False, self.lgd, self.capacity_share)
        elif self.variant == "lp_guard":
            action, _ = lp_action(feats, sc, eligible, self.loss_cap, self.promo_share, True, self.lgd, self.capacity_share)
        else:  # pragma: no cover
            raise ValueError(self.variant)
        out = pd.DataFrame({
            "account_id": snap["account_id"].to_numpy(),
            "decision_month": int(snap["snapshot_month"].iloc[0]) + 1,
            "action": action,
            "e_cli": sc["e"][:, 1], "e_promo": sc["e"][:, 2],
            "cate_cli": sc["cate"][:, 1], "cate_promo": sc["cate"][:, 2],
            "cate_lo_cli": sc["cate_lo"][:, 1], "cate_lo_promo": sc["cate_lo"][:, 2],
            "pd_hat": sc["pd_hat"],
            "eligible_cli": eligible[:, 1], "eligible_promo": eligible[:, 2],
            "drift_frozen": bool(frozen),
        })
        if self.log:
            self.history.append(out)
        return out

    def __call__(self, snap: pd.DataFrame) -> np.ndarray:
        return self.decide(snap)["action"].to_numpy(dtype=int)
