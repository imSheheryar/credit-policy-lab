"""Account population calibrated to the UCI credit-card panel.

Each account carries observed attributes (age, bureau score, credit limit, tenure, starting
utilization and spend) and *latent* attributes that only the simulator knows: the behavioural
segment, the latent default propensity ``risk`` and the spend-responsiveness ``s_resp``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_policy_lab.calibration import sample_quantiles
from credit_policy_lab.simulator.constants import SEG_PROBS, SEGMENT_NAMES

# Per-segment multipliers for the latent spend responsiveness
RESP_SCALE = np.array([1.20, 1.00, 0.85, 1.00, 1.00])
# Per-segment shift of the latent risk factor
RISK_SHIFT = np.array([-0.50, -0.10, 0.50, 0.30, -0.10])
# Per-segment credit-limit scaling relative to the UCI-calibrated limit
LIMIT_SCALE = np.array([1.10, 0.90, 0.60, 0.50, 1.00])
# Initial utilization: Beta(a, b) per segment
UTIL_BETA = np.array([[0.35, 6.0], [2.4, 3.4], [2.2, 2.6], [2.6, 2.8], [1.5, 3.0]])
# Monthly spend as a share of limit (before responsiveness and noise)
SPEND_RATE = np.array([0.35, 0.22, 0.18, 0.15, 0.18])


@dataclass
class Population:
    account_id: np.ndarray
    segment: np.ndarray
    risk: np.ndarray
    s_resp: np.ndarray
    age: np.ndarray
    tenure0: np.ndarray
    score0: np.ndarray
    limit0: np.ndarray
    util0: np.ndarray
    spend0: np.ndarray
    dpd0: np.ndarray
    household_id: np.ndarray
    region: np.ndarray
    device: np.ndarray

    def accounts_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "account_id": self.account_id,
                "age": self.age,
                "tenure_months_at_open": self.tenure0,
                "initial_bureau_score": self.score0,
                "initial_credit_limit": self.limit0,
                "initial_utilization": self.util0,
                "region": self.region,
                "device": self.device,
                "household_id": self.household_id,
            }
        )

    def ground_truth_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "account_id": self.account_id,
                "segment": [SEGMENT_NAMES[s] for s in self.segment],
                "latent_risk": self.risk,
                "latent_spend_responsiveness": self.s_resp,
            }
        )


def build_population(n: int, calibration: dict, rng: np.random.Generator) -> Population:
    seg = rng.choice(len(SEGMENT_NAMES), size=n, p=SEG_PROBS)

    risk = rng.normal(0.0, 1.0, n) + RISK_SHIFT[seg]
    from scipy.stats import norm

    score0 = np.clip(300 + 550 * norm.cdf(-0.85 * risk + 0.1) + rng.normal(0, 12, n), 300, 850).round()
    age = sample_quantiles(rng, calibration["age_q"], n).round()

    limit_usd = sample_quantiles(rng, calibration["credit_limit_usd_q"], n)
    limit0 = limit_usd * np.exp(0.0028 * (score0 - 650)) * LIMIT_SCALE[seg] * rng.lognormal(0, 0.20, n)
    limit0 = np.clip(np.round(limit0, -1), 300, 30_000)

    max_tenure = np.maximum(4, (age - 20) * 12)
    tenure0 = np.clip(rng.gamma(2.0, 18.0, n), 1, max_tenure).round()

    util0 = rng.beta(UTIL_BETA[seg, 0], UTIL_BETA[seg, 1]) * np.exp(-0.0015 * (score0 - 650))
    util0 = np.clip(util0, 0.001, 0.98)

    s_resp = rng.lognormal(-0.125, 0.40, n) * RESP_SCALE[seg]  # mean ~ 1 * scale
    spend0 = limit0 * SPEND_RATE[seg] * s_resp * rng.lognormal(-0.15, 0.30, n)

    dpd0 = (rng.uniform(0, 1, n) < 0.04).astype(int)

    # household pairs: consecutive household_member accounts share a budget
    household_id = np.full(n, -1, dtype=int)
    hh_idx = np.flatnonzero(seg == 4)
    hh_idx = hh_idx[: len(hh_idx) - (len(hh_idx) % 2)]
    household_id[hh_idx] = np.repeat(np.arange(len(hh_idx) // 2), 2)

    region = rng.choice(["north", "south", "east", "west"], size=n, p=[0.40, 0.30, 0.15, 0.15])
    device = rng.choice(["ios", "android", "web"], size=n, p=[0.35, 0.45, 0.20])

    return Population(
        account_id=np.arange(n),
        segment=seg,
        risk=risk,
        s_resp=s_resp,
        age=age,
        tenure0=tenure0,
        score0=score0,
        limit0=limit0,
        util0=util0,
        spend0=spend0,
        dpd0=dpd0,
        household_id=household_id,
        region=region,
        device=device,
    )
