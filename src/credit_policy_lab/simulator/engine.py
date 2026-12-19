"""Panel simulator engine.

Simulates a monthly card portfolio. At each billing cycle every active account receives an
action from the historical logging policy (or from a *forced* policy, used for counterfactual
policy-value evaluation with common random numbers). The engine returns:

* the *observable* tables an analytics team would have (accounts, monthly snapshots,
  decisions, 30/90-day outcomes, monthly portfolio summary);
* the *ground-truth* tables (latent segments, true logging propensities and potential
  outcomes for all three actions), used only for evaluation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from credit_policy_lab.config import Config
from credit_policy_lab.simulator.constants import A_CLI, A_PROMO, ACTION_NAMES, N_ACTIONS
from credit_policy_lab.simulator.dgp import DGPParams, StateView, potential_outcomes, sigmoid
from credit_policy_lab.simulator.logging import logging_probs
from credit_policy_lab.simulator.population import Population, build_population

PolicyFn = Callable[[pd.DataFrame], np.ndarray]


@dataclass
class SimResult:
    accounts: pd.DataFrame
    snapshots: pd.DataFrame
    decisions: pd.DataFrame
    outcomes: pd.DataFrame
    monthly_summary: pd.DataFrame
    gt_accounts: pd.DataFrame
    gt_potential_outcomes: pd.DataFrame | None = None
    gt_logging_propensity: pd.DataFrame | None = None
    extra: dict = field(default_factory=dict)


def _sample_categorical(u: np.ndarray, probs: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probs, axis=1)
    return (u[:, None] > cdf).sum(axis=1).astype(int)


class Simulator:
    def __init__(self, cfg: Config, calibration: dict, seed: int | None = None):
        self.cfg = cfg
        self.cal = calibration
        self.seed = int(seed if seed is not None else cfg.seed)
        s = cfg.sim
        self.params = DGPParams(
            apr=s["apr"],
            promo_apr=s["promo_apr"],
            funding_rate=s["funding_rate"],
            interchange_rate=s["interchange_rate"],
            lgd=s["lgd"],
            promo_fee=s["promo_fee"],
            promo_terms_months=s["promo_terms_months"],
            cli_multiplier=s["cli_multiplier"],
        )
        self.n = int(s["n_accounts"])
        self.d_start, self.d_end = s["decision_months"]
        self.drift_month = int(s["drift_month"])
        self.capacity_share = float(s["underwriting_capacity_share"])
        self.pop: Population = build_population(self.n, calibration, np.random.default_rng(self.seed))

    # ------------------------------------------------------------------ helpers
    def _household_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        hh = self.pop.household_id
        a, b = [], []
        for hid in np.unique(hh[hh >= 0]):
            members = np.flatnonzero(hh == hid)
            if len(members) == 2:
                a.append(members[0])
                b.append(members[1])
        return np.asarray(a, dtype=int), np.asarray(b, dtype=int)

    def _snapshot_frame(self, m: int, alive: np.ndarray, st: StateView, payment_prev: np.ndarray) -> pd.DataFrame:
        idx = np.flatnonzero(alive)
        return pd.DataFrame(
            {
                "snapshot_month": m - 1,
                "account_id": idx,
                "credit_limit": st.limit[idx],
                "statement_balance": st.util[idx] * st.limit[idx],
                "utilization": st.util[idx],
                "spend_30d": st.spend_prev[idx],
                "payment_30d": payment_prev[idx],
                "dpd_months": st.dpd[idx],
                "promo_active": (st.promo_remaining[idx] > 0).astype(int),
                "promo_months_remaining": st.promo_remaining[idx],
                "bureau_score": st.score[idx],
                "tenure_months": st.tenure[idx],
            }
        )

    # ------------------------------------------------------------------ main loop
    def run(self, forced_policy: PolicyFn | None = None, store_gt: bool = True, collect_panel: bool = True,
            forced_start_month: int | None = None) -> SimResult:
        rng = np.random.default_rng(self.seed)
        n = self.n
        pop = self.pop
        p = self.params

        # state
        limit = pop.limit0.astype(float).copy()
        util = pop.util0.astype(float).copy()
        spend_prev = pop.spend0.astype(float).copy()
        score = pop.score0.astype(float).copy()
        dpd = pop.dpd0.astype(int).copy()
        promo_rem = np.zeros(n, dtype=int)
        alive = np.ones(n, dtype=bool)
        payment_prev = np.maximum(0.0, util * limit * 0.9)

        default_next = np.zeros((16, n), dtype=bool)
        hh_a, hh_b = self._household_arrays()

        snaps, decs, outs, summ = [], [], [], []
        gt_store: dict[str, dict[int, np.ndarray]] = {}
        gt_ids: dict[int, np.ndarray] = {}
        gt_prop: dict[int, np.ndarray] = {}
        last_month = 13
        eps_score_draws = rng.normal(0, 1, (last_month + 1, n))

        for m in range(2, last_month + 1):
            tenure = pop.tenure0 + (m - 1)
            if m == self.drift_month:
                # macro shock: bureau scores fall, utilization rises
                score = np.clip(score - 45.0, 300, 850)
                util = np.clip(util + 0.08, 0.0, 0.98)
            st = StateView(limit=limit, util=util, spend_prev=spend_prev, score=score, tenure=tenure, dpd=dpd, promo_remaining=promo_rem)

            snap_df = self._snapshot_frame(m, alive, st, payment_prev)
            if collect_panel:
                snaps.append(snap_df)

            idx = np.flatnonzero(alive)
            n_alive = len(idx)

            # --- action assignment -------------------------------------------------
            if forced_policy is None:
                probs = logging_probs(score, util, tenure, dpd)
            else:
                probs = logging_probs(score, util, tenure, dpd)  # drawn anyway to keep CRN
            u_offer = rng.random(n)
            offer = _sample_categorical(u_offer, probs)
            if forced_policy is not None and (forced_start_month is None or m >= forced_start_month):
                # the snapshot holds the alive accounts (in index order), so the policy's actions
                # map one-to-one onto ``idx``
                act = np.asarray(forced_policy(snap_df), dtype=int)
                assert act.shape == idx.shape, f"forced policy must return {len(idx)} actions, got {act.shape}"
                forced = np.zeros(n, dtype=int)
                forced[idx] = act
                offer = forced

            cap = max(1.0, self.capacity_share * n_alive)
            n_offers = int(((offer != 0) & alive).sum())
            grant_prob = min(1.0, cap / n_offers) if n_offers > 0 else 1.0
            u_grant = rng.random(n)
            granted = (offer != 0) & (u_grant < grant_prob) & alive
            applied = np.where(granted, offer, 0)
            n_granted = int(granted.sum())
            congestion = max(0.0, n_granted / cap - 1.0)

            # --- household shared-budget interference ------------------------------
            mult_cli = np.ones(n)
            mult_promo = np.ones(n)
            if len(hh_a) > 0:
                both = (applied[hh_a] != 0) & (applied[hh_b] != 0)
                mult_promo[hh_b[both]] = 1.0 - p.household_promo_displacement * (applied[hh_b[both]] == A_PROMO)
                mult_cli[hh_b[both]] = 1.0 - p.household_cli_displacement * (applied[hh_b[both]] == A_CLI)

            # --- noise (common random numbers across actions) ----------------------
            eps_spend = rng.normal(0, 1, n)
            eps_util = rng.normal(0, 1, n)
            u_def = rng.random(n)
            u_dpd = rng.random(n)

            po = potential_outcomes(
                st, pop.segment, pop.risk, pop.s_resp, p, eps_spend, eps_util, mult_cli, mult_promo, congestion
            )

            a = applied
            arange = np.arange(n)
            spend_o = po.spend[a, arange]
            util_next_o = po.util_next[a, arange]
            limit_new = np.where(a == A_CLI, limit * p.cli_multiplier, limit)
            rev_bal_o = po.rev_bal[a, arange]
            cash_o = po.cash_margin[a, arange]
            profit_o = po.profit[a, arange]
            default_now = alive & (u_def < po.p_next_month[a, arange])
            default_next[m, :] = default_now

            # true marginal propensity of the *applied* action (accounting for capacity)
            e_applied = probs.copy()
            e_applied[:, 0] = probs[:, 0] + (probs[:, 1] + probs[:, 2]) * (1.0 - grant_prob)
            e_applied[:, 1:] = probs[:, 1:] * grant_prob
            if store_gt and (self.d_start <= m <= self.d_end):
                gt_prop[m] = (idx.copy(), e_applied[idx].copy())

            if collect_panel and (self.d_start <= m <= self.d_end):
                decs.append(
                    pd.DataFrame(
                        {
                            "decision_month": m,
                            "account_id": idx,
                            "offer_action": offer[idx],
                            "applied_action": a[idx],
                            "granted_flag": granted[idx].astype(int),
                        }
                    )
                )
                outs.append(
                    pd.DataFrame(
                        {
                            "decision_month": m,
                            "account_id": idx,
                            "spend_30d": spend_o[idx],
                            "revolving_balance_30d": rev_bal_o[idx],
                            "exposure_30d": po.ead[a, arange][idx],
                            "interest_income": po.interest[a, arange][idx],
                            "interchange": po.interchange[a, arange][idx],
                            "funding_cost": po.funding[a, arange][idx],
                            "promo_fee": po.promo_fee[a, arange][idx],
                            "fraud_loss": po.fraud[a, arange][idx],
                            "cash_margin": cash_o[idx],
                            "default_next_30d": default_now[idx].astype(int),
                        }
                    )
                )
                pass
            if collect_panel:
                summ.append(
                    {
                        "month": m,
                        "n_active": n_alive,
                        "n_offers": n_offers,
                        "n_granted": n_granted,
                        "grant_prob": grant_prob,
                        "congestion": congestion,
                        "total_profit_ra": float(profit_o[idx].sum()),
                        "total_cash_margin": float(cash_o[idx].sum()),
                        "total_ead": float(po.ead[a, arange][idx].sum()),
                        "total_el": float(po.el[a, arange][idx].sum()),
                        "loss_rate": float(po.el[a, arange][idx].sum() / max(po.ead[a, arange][idx].sum(), 1)),
                        "mean_pd90": float(po.pd90[a, arange][idx].mean()),
                        "promo_share": float((a[idx] == A_PROMO).mean()),
                        "cli_share": float((a[idx] == A_CLI).mean()),
                        "mean_profit_per_active": float(profit_o[idx].mean()),
                        "share_negative_margin": float((profit_o[idx] <= 0).mean()),
                    }
                )

            if store_gt and (self.d_start <= m <= self.d_end) and collect_panel:
                for key in ("spend", "rev_bal", "ead", "pd90", "cash_margin", "profit", "el", "interest", "interchange", "fraud"):
                    gt_store.setdefault(key, {})[m] = getattr(po, key)[:, idx].copy()
                gt_ids[m] = idx.copy()

            # --- state transition under the applied action ------------------------
            prev_bal = util * limit
            new_bal = util_next_o * limit_new
            payment = np.maximum(0.0, prev_bal + spend_o - new_bal)

            util = np.where(alive, util_next_o, util)
            limit = np.where(alive, limit_new, limit)
            spend_prev = np.where(alive, spend_o, spend_prev)
            payment_prev = np.where(alive, payment, payment_prev)
            promo_rem = np.where(alive, np.where(a == A_PROMO, p.promo_terms_months, np.maximum(0, promo_rem - 1)), promo_rem)

            seg = pop.segment
            dpd_delta = (
                p.seg("dpd_delta_cli")[seg] * (a == A_CLI) + p.seg("dpd_delta_promo")[seg] * (a == A_PROMO)
            )
            p_dpd = sigmoid(
                -3.5 + 1.5 * pop.risk + 2.0 * (util_next_o > 0.85) + dpd_delta + 0.8 * (dpd >= 1)
            )
            dpd_event = u_dpd < p_dpd
            dpd = np.where(alive, np.where(dpd_event, np.minimum(3, dpd + 1), 0), dpd)

            score = np.clip(
                score - 8.0 * (dpd >= 1) - 2.0 * (util_next_o > 0.9) + 1.2 + 1.5 * eps_score_draws[m], 300, 850
            )
            score = np.where(alive, score, score)
            alive = alive & ~default_now

        # -------------------------------------------------------------- assemble
        res = SimResult(
            accounts=pop.accounts_frame() if collect_panel else pd.DataFrame(),
            snapshots=pd.concat(snaps, ignore_index=True) if snaps else pd.DataFrame(),
            decisions=pd.concat(decs, ignore_index=True) if decs else pd.DataFrame(),
            outcomes=pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(),
            monthly_summary=pd.DataFrame(summ),
            gt_accounts=pop.ground_truth_frame() if store_gt else pd.DataFrame(),
        )
        if collect_panel and len(res.outcomes):
            res.outcomes = self._add_90d_default(res.outcomes, default_next)
        if store_gt and collect_panel and gt_store:
            res.gt_potential_outcomes = self._gt_long(gt_store, gt_ids)
            res.gt_logging_propensity = self._prop_long(gt_prop)
        return res

    # ------------------------------------------------------------------ assembly helpers
    @staticmethod
    def _add_90d_default(outcomes: pd.DataFrame, default_next: np.ndarray) -> pd.DataFrame:
        m = outcomes["decision_month"].to_numpy()
        acc = outcomes["account_id"].to_numpy()
        flag = (
            default_next[m, acc].astype(int)
            + default_next[m + 1, acc].astype(int)
            + default_next[m + 2, acc].astype(int)
        )
        flag = np.minimum(flag, 1)
        first = np.where(default_next[m, acc], 1, np.where(default_next[m + 1, acc], 2, np.where(default_next[m + 2, acc], 3, 0)))
        outcomes = outcomes.copy()
        outcomes["default_90d"] = flag
        outcomes["default_month_offset"] = first
        return outcomes

    @staticmethod
    def _gt_long(gt_store: dict, gt_ids: dict) -> pd.DataFrame:
        frames = []
        keys = list(gt_store.keys())
        for m, ids in gt_ids.items():
            n_alive = len(ids)
            data = {
                "decision_month": m,
                "account_id": np.tile(ids, N_ACTIONS),
                "action": np.repeat(np.arange(N_ACTIONS), n_alive),
                "action_name": np.repeat(np.array(ACTION_NAMES), n_alive),
            }
            for key in keys:
                data[key] = gt_store[key][m].reshape(-1)
            frames.append(pd.DataFrame(data))
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _prop_long(gt_prop: dict[int, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
        frames = []
        for m, (ids, arr) in gt_prop.items():
            frames.append(
                pd.DataFrame(
                    {
                        "decision_month": m,
                        "account_id": ids,
                        "true_e_hold": arr[:, 0],
                        "true_e_cli": arr[:, 1],
                        "true_e_promo": arr[:, 2],
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)
