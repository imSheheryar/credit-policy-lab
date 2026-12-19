"""Structural data-generating process (DGP) for the monthly credit-limit / promo decision.

For every account-month the simulator draws *potential outcomes* for all three actions using
common random numbers, so that individual treatment effects are well defined:

    Y_a  = (spend_a, revolving_balance_a, exposure_a, PD90_a, cash_margin_a, profit_a)

The profit equation follows the brief's margin definition:

    profit(a) = interchange + net_interest - funding_cost - fraud_loss
                - promo_fee - PD90(a) * EAD(a) * LGD

Key structural mechanisms (documented causal assumptions):

1. CLI (+15% limit)
   * spend lift proportional to unused headroom ``(1 - utilization)``, latent spend
     responsiveness ``s_resp`` and segment; newer customers are more responsive.
   * utilization drift up for credit-hungry segments (they consume the new headroom).
   * a logit shift in the 90-day default hazard for fragile / opportunistic segments
     (negative credit uplift); the hazard also rises mechanically when the new utilization
     exceeds 90%.
2. Promo APR (0% for 6 months)
   * spend lift strongest for high-utilization revolvers.
   * balance build-up during the promo for low-balance customers (profitable) and
     interest cannibalization for customers who already carry a balance (unprofitable).
   * riskier post-promo balance growth for fragile / opportunistic segments.
3. Interference
   * household shared budget: if both household members are treated, the second member's
     spend response is displaced (spillover; SUTVA violation).
   * underwriting queue congestion: fraud losses grow with the volume of approvals
     (shared fraud-review queue).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from credit_policy_lab.simulator.constants import A_CLI, A_PROMO, N_ACTIONS


@dataclass
class DGPParams:
    apr: float
    promo_apr: float
    funding_rate: float
    interchange_rate: float
    lgd: float
    promo_fee: float
    promo_terms_months: int
    cli_multiplier: float
    spend_sigma: float = 0.35
    util_ar: float = 0.85
    util_sigma: float = 0.05
    pd_intercept: float = -6.6
    pd_risk_coef: float = 1.6
    # expected post-promo carry: share of promo-built balance retained after the 0% window
    carry_retention: tuple[float, ...] = (0.40, 0.35, 0.30, 0.30, 0.35)
    carry_months: int = 3
    # per-segment parameters, indexed by segment code
    spend_cli_resp: tuple[float, ...] = (1.0, 0.8, 0.5, 0.6, 0.85)
    spend_promo_resp: tuple[float, ...] = (0.4, 1.0, 0.9, 1.3, 0.75)
    util_kappa_cli: tuple[float, ...] = (0.0, 0.25, 0.55, 0.45, 0.30)
    util_kappa_promo: tuple[float, ...] = (0.12, 0.10, 0.08, 0.12, 0.06)
    pd_delta_cli: tuple[float, ...] = (0.0, 0.05, 0.25, 0.35, 0.08)
    pd_delta_promo: tuple[float, ...] = (-0.03, 0.0, 0.30, 0.30, 0.0)
    dpd_delta_cli: tuple[float, ...] = (0.0, 0.0, 0.30, 0.30, 0.0)
    dpd_delta_promo: tuple[float, ...] = (0.0, 0.0, 0.20, 0.20, 0.0)
    fraud_rate: tuple[float, ...] = (0.0003, 0.0004, 0.001, 0.006, 0.0004)
    household_promo_displacement: float = 0.45  # second member keeps 55% of the promo lift
    household_cli_displacement: float = 0.25    # second member keeps 75% of the CLI lift
    congestion_fraud_mult: float = 2.0
    _arr: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for k in (
            "spend_cli_resp",
            "spend_promo_resp",
            "util_kappa_cli",
            "util_kappa_promo",
            "pd_delta_cli",
            "pd_delta_promo",
            "dpd_delta_cli",
            "dpd_delta_promo",
            "fraud_rate",
            "carry_retention",
        ):
            self._arr[k] = np.asarray(getattr(self, k), dtype=float)

    def seg(self, name: str) -> np.ndarray:
        return self._arr[name]


@dataclass
class StateView:
    """Point-in-time state at the start of the decision month (end of previous statement)."""

    limit: np.ndarray          # current credit limit
    util: np.ndarray           # statement utilization
    spend_prev: np.ndarray     # spend in previous 30 days
    score: np.ndarray          # observed bureau score
    tenure: np.ndarray         # months since open
    dpd: np.ndarray            # months past due (0 = current)
    promo_remaining: np.ndarray  # months of 0% APR still active


@dataclass
class PotentialOutcomes:
    spend: np.ndarray        # (A, N)
    util_next: np.ndarray
    rev_bal: np.ndarray
    ead: np.ndarray
    interest: np.ndarray
    interchange: np.ndarray
    funding: np.ndarray
    promo_fee: np.ndarray
    fraud: np.ndarray
    pd90: np.ndarray
    p_next_month: np.ndarray
    el: np.ndarray
    cash_margin: np.ndarray
    profit: np.ndarray       # risk-adjusted profit


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def potential_outcomes(
    st: StateView,
    segment: np.ndarray,
    risk: np.ndarray,
    s_resp: np.ndarray,
    p: DGPParams,
    eps_spend: np.ndarray,
    eps_util: np.ndarray,
    mult_cli: np.ndarray,
    mult_promo: np.ndarray,
    congestion: float,
) -> PotentialOutcomes:
    n = st.limit.shape[0]
    mu = st.spend_prev * 1.02
    headroom = np.clip(1.0 - st.util, 0.0, 1.0)
    tenure_boost = 1.0 + 0.008 * np.maximum(0.0, 36.0 - st.tenure)
    noise_mult = np.exp(p.spend_sigma * eps_spend - 0.5 * p.spend_sigma**2)

    lift_cli = mu * s_resp * p.seg("spend_cli_resp")[segment] * (0.035 * headroom + 0.004) * tenure_boost * mult_cli
    lift_promo = mu * s_resp * p.seg("spend_promo_resp")[segment] * (0.03 + 0.20 * st.util) * tenure_boost * mult_promo

    spend = np.zeros((N_ACTIONS, n))
    spend[0] = mu
    spend[A_CLI] = mu + lift_cli
    spend[A_PROMO] = mu + lift_promo
    spend = spend * noise_mult[None, :]

    limit_new = np.zeros((N_ACTIONS, n))
    limit_new[0] = st.limit
    limit_new[A_CLI] = st.limit * p.cli_multiplier
    limit_new[A_PROMO] = st.limit

    ar = p.util_ar * st.util + p.util_sigma * eps_util
    kappa_cli = p.seg("util_kappa_cli")[segment] * headroom * 0.15 * mult_cli
    kappa_promo = p.seg("util_kappa_promo")[segment] + 0.04 * st.util * (segment != 0)
    util_next = np.zeros((N_ACTIONS, n))
    util_next[0] = ar
    util_next[A_CLI] = ar + kappa_cli
    util_next[A_PROMO] = ar + kappa_promo
    util_next = np.clip(util_next, 0.0, 0.98)

    rev_bal = util_next * limit_new
    ead = rev_bal + 0.5 * spend

    in_promo = np.zeros((N_ACTIONS, n), dtype=bool)
    in_promo[0] = st.promo_remaining > 0
    in_promo[A_CLI] = st.promo_remaining > 0
    in_promo[A_PROMO] = True
    apr_eff = np.where(in_promo, p.promo_apr, p.apr)
    interest = rev_bal * apr_eff / 12.0
    # expected interest on the promo-built balance retained after the 0% window
    promo_bal = kappa_promo * st.limit
    carry_income = np.zeros((N_ACTIONS, n))
    carry_income[A_PROMO] = (
        promo_bal
        * p.seg("carry_retention")[segment][None, :]
        * max(0.0, p.apr - p.funding_rate)
        / 12.0
        * p.carry_months
    )
    interchange = spend * p.interchange_rate
    funding = (rev_bal + 0.5 * spend) * p.funding_rate / 12.0
    promo_fee = np.zeros((N_ACTIONS, n))
    promo_fee[A_PROMO] = p.promo_fee
    fraud = (
        p.seg("fraud_rate")[segment][None, :]
        * (1.0 + p.congestion_fraud_mult * congestion)
        * ead
        * 0.9
    )

    # 90-day default hazard
    base_logit = (
        p.pd_intercept
        + p.pd_risk_coef * risk
        + 0.7 * (st.util > 0.85)
        + 1.0 * (st.dpd >= 1)
    )[None, :]
    is_promo = np.zeros((N_ACTIONS, n), dtype=bool)
    is_promo[A_PROMO] = True
    seg_pd_cli = p.seg("pd_delta_cli")[segment][None, :] * (A_CLI == np.arange(N_ACTIONS))[:, None] * (
        0.5 + st.util
    )[None, :]
    seg_pd_promo = p.seg("pd_delta_promo")[segment][None, :] * is_promo
    logit = base_logit + seg_pd_cli + seg_pd_promo + 0.5 * (util_next > 0.9)

    esc_promo = 0.10 * is_promo
    esc_hold = 0.02
    survive = np.ones((N_ACTIONS, n))
    for k in range(3):
        survive *= 1.0 - sigmoid(logit + k * (esc_hold + esc_promo))
    pd90 = 1.0 - survive
    p_next = sigmoid(logit)
    el = pd90 * ead * p.lgd

    cash = interchange + interest + carry_income - funding - promo_fee - fraud
    profit = cash - el

    return PotentialOutcomes(
        spend=spend,
        util_next=util_next,
        rev_bal=rev_bal,
        ead=ead,
        interest=interest,
        interchange=interchange,
        funding=funding,
        promo_fee=promo_fee,
        fraud=fraud,
        pd90=pd90,
        p_next_month=p_next,
        el=el,
        cash_margin=cash,
        profit=profit,
    )
