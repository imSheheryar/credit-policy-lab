"""Switchback / cluster-randomisation lab: when user-level A/B tests misstate policy value.

Reduced-form model of the CLI-spend experiment with the interference channels present in the
portfolio simulator:

* **effect heterogeneity**: unit effect tau_i = tau * exp(normal(0, 0.35)) (credit-hungry units respond more)
* **household spillover**: treating the partner of a household cannibalises part of the shared
  spending budget: Y_i gets ``- spillover * tau_i * T_partner``
* **underwriting capacity**: if the share of treated units exceeds capacity c, only c/treated-share
  of offers are granted -> realised effect scales by the grant probability (queue congestion)
* **carryover**: the effect persists after the offer stops: ``eff_t = max(T_eff_t, lam * eff_{t-1})``
  (promo_apr_6m is a 6-month offer, so a control period right after a treated switchback period
  is still partly treated)
* **common noise**: time-period shocks shared by everyone in a period (the reason switchback needs
  period-clustered inference)

Designs compared over Monte Carlo replications:

* ``user_ab``           - Bernoulli(0.5) per unit, every period (what dashboards default to)
* ``cluster_ab``        - randomise whole households (removes the partner-contamination channel)
* ``switchback``        - whole portfolio on/off by period; naive estimate
* ``switchback_burnin`` - drop the first period after each switch (carryover washout)

The estimand is the **policy value of a full rollout** (all eligible units treated, capacity
congestion at rollout scale) vs the current state (no treatment). We report the bias of each
design's estimate against that estimand, its 95% CI coverage, and RMSE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_policy_lab.simulator.constants import SEG_PROBS


def make_population(n: int, rng: np.random.Generator) -> dict:
    n_hh = int(n * SEG_PROBS[-1])  # 8% household members, 2 per household
    hh_member = np.zeros(n, dtype=bool)
    hh_member[:n_hh] = True
    rng.shuffle(hh_member)
    partner = np.full(n, -1, dtype=int)
    members = np.flatnonzero(hh_member)
    partner[members[::2]] = members[1::2]
    partner[members[1::2]] = members[::2]
    tau_i = 0.045 * rng.lognormal(0, 0.35, n)  # spend lift as a fraction of spend
    return {"partner": partner, "tau": tau_i, "n_hh_members": n_hh}


def simulate_design(
    design: str,
    pop: dict,
    cfg: dict,
    rng: np.random.Generator,
    n_periods: int = 8,
    tau_mean: float = 0.045,
    spend_sd: float = 0.3,
) -> dict:
    n = len(pop["tau"])
    partner, tau = pop["partner"], pop["tau"]
    cap = cfg["capacity_share"]
    lam, spill = cfg["carryover_decay"], cfg["spillover_share"]
    burn = design == "switchback_burnin"
    y_sum = np.zeros((n_periods, 2))  # [treat, control]
    y_sq = np.zeros((n_periods, 2))
    y_cnt = np.zeros((n_periods, 2))
    design = "switchback" if design == "switchback_burnin" else design
    period_shock = rng.normal(0, 0.03, n_periods)
    prev_eff = np.zeros(n)
    if design == "user_ab":
        T = (rng.random((n_periods, n)) < 0.5).astype(float)
    elif design == "cluster_ab":
        hh_unit = np.full(n, -1)
        hh_unit[partner >= 0] = np.minimum(np.arange(n)[partner >= 0], partner[partner >= 0])
        cl_ids = np.where(hh_unit >= 0, hh_unit, np.arange(n))
        assign = {c: float(rng.random() < 0.5) for c in np.unique(cl_ids)}
        T = np.repeat([[assign[c] for c in cl_ids]], n_periods, axis=0).astype(float)
    elif burn:
        # 2-period blocks per arm (T,T,C,C,...); the first period of each block is a carryover washout
        T = np.repeat([((np.arange(n_periods) // 2) % 2 == 0).astype(float)], n, axis=0).T
    else:
        # alternate 1 period per arm (T,C,T,C,...)
        flip = (np.arange(n_periods) % 2 == 0).astype(float)
        T = np.repeat(flip[:, None], n, axis=1)
    for t in range(n_periods):
        T_t = T[t]
        treated_share = T_t.mean()
        grant = min(1.0, cap / treated_share) if treated_share > 0 else 1.0
        T_eff = T_t * grant  # throttled grants: some treated units get no offer
        spill_t = np.zeros(n)
        has = partner >= 0
        spill_t[has] = -spill * tau[has] * T_eff[partner[has]]
        eff = np.maximum(T_eff, lam * prev_eff)  # decayed persistence of past offers
        y = 1.0 + tau * eff + spill_t + rng.normal(0, spend_sd, n) + period_shock[t]
        keep = np.ones(n, dtype=bool)
        if burn:
            keep = np.full(n, t % 2 == 1)  # measure only the second period of each 2-period block
        for arm, mask in ((0, T_t == 1), (1, T_t == 0)):
            sel = mask & keep
            y_sum[t, arm] += y[sel].sum()
            y_sq[t, arm] += (y[sel] ** 2).sum()
            y_cnt[t, arm] += sel.sum()
        prev_eff = eff
    # period-level aggregation (cluster-robust by period, as in a real switchback analysis)
    m_t = np.where(y_cnt[:, 0] > 0, y_sum[:, 0] / np.maximum(y_cnt[:, 0], 1), np.nan)
    m_c = np.where(y_cnt[:, 1] > 0, y_sum[:, 1] / np.maximum(y_cnt[:, 1], 1), np.nan)
    if design == "switchback":
        # pair each treated period with the next measured control period (adjacent for the naive
        # design, one block later once the washout period is dropped)
        pairs = [(t, np.flatnonzero(~np.isnan(m_c[np.arange(n_periods) > t])) + t + 1) for t in np.flatnonzero(~np.isnan(m_t))]
        diffs = np.array([m_t[t] - m_c[rest[0]] for t, rest in pairs if len(rest)])
    else:
        diffs = m_t - m_c
    # sampling variance of each period's difference: user-level (classic Welch) for A/B designs,
    # period-level (cluster-robust) for switchback, where one period is one randomisation block
    var_ab = (y_sq[:, 0] / np.maximum(y_cnt[:, 0], 1) - m_t**2) / np.maximum(y_cnt[:, 0], 1) + \
             (y_sq[:, 1] / np.maximum(y_cnt[:, 1], 1) - m_c**2) / np.maximum(y_cnt[:, 1], 1)
    if design != "switchback":
        se = float(np.sqrt(np.nanmean(np.where(np.isnan(diffs), np.nan, var_ab))) / np.sqrt(np.sum(~np.isnan(diffs))))
        diffs = diffs[~np.isnan(diffs)]
        return {"estimate": float(diffs.mean()) if len(diffs) else np.nan, "se": se, "n_periods_used": len(diffs)}
    diffs = diffs[~np.isnan(diffs)]
    est = float(diffs.mean()) if len(diffs) else np.nan
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else np.nan
    return {"estimate": est, "se": se, "n_periods_used": len(diffs)}


def true_rollout_effect(pop: dict, cfg: dict, tau_mean: float = 0.045) -> float:
    """Analytic policy value of full rollout vs none (in spend units, relative): capacity + spillover at 100% treated."""
    tau = pop["tau"]
    has = pop["partner"] >= 0
    g = min(1.0, cfg["capacity_share"])
    # everyone treated: each unit gets tau*g, loses spill*g*tau on average among household members
    spill_loss = np.zeros(len(tau))
    spill_loss[has] = cfg["spillover_share"] * g * tau[has]
    return float(np.mean(g * tau - spill_loss))


def run_switchback_lab(cfg: dict, n_reps: int, n_units: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pop = make_population(n_units, rng)
    truth = true_rollout_effect(pop, cfg)
    designs = ["user_ab", "cluster_ab", "switchback", "switchback_burnin"]
    recs = []
    for rep in range(n_reps):
        for d in designs:
            r = simulate_design(d, pop, cfg, rng)
            recs.append({"rep": rep, "design": d, **r})
    df = pd.DataFrame(recs)
    df["bias"] = df["estimate"] - truth
    df["covered"] = (df["estimate"] - 1.96 * df["se"] <= truth) & (truth <= df["estimate"] + 1.96 * df["se"])
    summ = df.groupby("design").agg(
        estimate_mean=("estimate", "mean"), bias_mean=("bias", "mean"), bias_sd=("bias", "std"),
        rmse=("bias", lambda b: float(np.sqrt(np.mean(b**2)))), coverage=("covered", "mean"),
        periods_used=("n_periods_used", "mean"),
    ).reset_index()
    summ["bias_pct_of_truth"] = 100 * summ["bias_mean"] / truth
    return {"truth": truth, "summary": summ, "reps": df}
