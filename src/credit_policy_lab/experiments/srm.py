"""Sample-Ratio-Mismatch (SRM) lab.

Randomisation is the one thing an A/B test must get right; if the *observed* split differs from the
*designed* split, the experiment is broken and any lift read is untrustworthy. We simulate a clean
50/50 CLI A/B test, then inject four realistic logging/pipeline bugs:

1. ``clean``                - no bug
2. ``sdk_drop``             - 6% of treated users' post-exposure events never arrive (mobile SDK outage)
3. ``eligibility_filter``   - a post-randomisation filter ("tenure >= 3 months") is coded only on the
                              treated branch, silently deleting short-tenure treated users
4. ``biased_hash``          - assignment hash uses a feature that correlates with Android devices
                              (treatment probability 0.44 for Android, 0.53 elsewhere)
5. ``delayed_logging``      - 5% of treated users log with > 24h delay and miss the analysis cut

Guards (the order a rigorous experiment-review process applies them):

* overall SRM chi-square test on observed assignment counts (alpha = 0.001)
* per-dimension SRM on every pre-registered segment (device, region, tenure bucket) with a
  Bonferroni correction - catches bugs that cancel out in aggregate ("Simpson SRM")
* metric read is blocked if *any* guard fails
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class SRMScenario:
    name: str
    description: str


SCENARIOS = [
    SRMScenario("clean", "No bug (sanity check the guard does not fire)"),
    SRMScenario("sdk_drop", "6% of treated users' events missing (SDK outage)"),
    SRMScenario("eligibility_filter", "Post-randomisation filter applied to treated only"),
    SRMScenario("biased_hash", "Hash leaks device type: treated prob 0.44 on Android"),
    SRMScenario("delayed_logging", "5% of treated users log after the analysis cut"),
]


def make_users(n: int, rng: np.random.Generator) -> pd.DataFrame:
    device = rng.choice(["ios", "android", "web"], size=n, p=[0.4, 0.45, 0.15])
    region = rng.choice(["north", "south", "east", "west"], size=n, p=[0.3, 0.25, 0.25, 0.2])
    tenure = rng.gamma(2.0, 8.0, size=n)  # months
    spend_pre = rng.lognormal(8.2, 0.6, size=n) * (1 + 0.3 * (tenure > 12))
    return pd.DataFrame({"user_id": np.arange(n), "device": device, "region": region, "tenure": tenure, "spend_pre": spend_pre})


def assign(users: pd.DataFrame, scenario: str, rng: np.random.Generator) -> pd.DataFrame:
    n = len(users)
    u = rng.random(n)
    if scenario == "biased_hash":
        p_t = np.where(users["device"].to_numpy() == "android", 0.44, 0.53)
        treat = (u < p_t).astype(int)
    else:
        treat = (u < 0.5).astype(int)
    df = users.assign(treat=treat)
    keep = np.ones(n, dtype=bool)
    if scenario == "sdk_drop":
        keep = ~((df.treat == 1) & (rng.random(n) < 0.06))
    elif scenario == "eligibility_filter":
        short = df.tenure < 3
        keep = ~(short & (df.treat == 1))
    elif scenario == "delayed_logging":
        keep = ~((df.treat == 1) & (rng.random(n) < 0.05))
    df = df[keep].reset_index(drop=True)
    # observed metric: 30-day spend, true effect +4.5% of pre-period spend
    tau = 0.045 * df.spend_pre
    df["spend_post"] = df.spend_pre * rng.lognormal(0, 0.35, len(df)) + tau * df.treat + rng.normal(0, 300, len(df))
    return df


def srm_guard(df: pd.DataFrame, expected_ratio: float = 0.5, alpha: float = 0.001,
              dims: tuple[str, ...] = ("device", "region", "tenure_bucket")) -> dict:
    d = df.copy()
    d["tenure_bucket"] = pd.cut(d["tenure"], [-1, 3, 12, 1e9], labels=["<3m", "3-12m", ">12m"])
    n_t, n_c = int((d.treat == 1).sum()), int((d.treat == 0).sum())
    n = n_t + n_c
    exp_t, exp_c = n * expected_ratio, n * (1 - expected_ratio)
    chi2 = (n_t - exp_t) ** 2 / exp_t + (n_c - exp_c) ** 2 / exp_c
    p_overall = 1 - stats.chi2.cdf(chi2, df=1)
    per_dim = []
    for dim in dims:
        for lvl, g in d.groupby(dim, observed=True):
            k_t, k_c = int((g.treat == 1).sum()), int((g.treat == 0).sum())
            m = k_t + k_c
            if m < 30:
                continue
            e_t = m * expected_ratio
            c2 = (k_t - e_t) ** 2 / e_t + (k_c - m * (1 - expected_ratio)) ** 2 / (m * (1 - expected_ratio))
            p = 1 - stats.chi2.cdf(c2, df=1)
            per_dim.append({"dimension": dim, "level": str(lvl), "n": m, "treat_share": k_t / m, "p_value": p})
    per_dim_df = pd.DataFrame(per_dim)
    k = len(per_dim_df)
    per_dim_df["flagged"] = per_dim_df["p_value"] < alpha / max(k, 1)
    naive_lift = float(d.loc[d.treat == 1, "spend_post"].mean() - d.loc[d.treat == 0, "spend_post"].mean())
    naive_lift_rel = naive_lift / d.loc[d.treat == 0, "spend_post"].mean()
    return {
        "n": n, "n_treat": n_t, "n_control": n_c, "treat_share": n_t / n,
        "chi2": float(chi2), "p_overall": float(p_overall),
        "srm_overall": bool(p_overall < alpha),
        "srm_any_dimension": bool(per_dim_df["flagged"].any()) if k else False,
        "metric_read_allowed": not (p_overall < alpha or (k > 0 and bool(per_dim_df["flagged"].any()))),
        "naive_lift_rel": naive_lift_rel,
        "per_dimension": per_dim_df,
    }


def run_srm_lab(n_users: int, seed: int, alpha: float = 0.001) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    users = make_users(n_users, rng)
    out = {}
    for sc in SCENARIOS:
        df = assign(users, sc.name, rng)
        res = srm_guard(df, alpha=alpha)
        res["description"] = sc.description
        out[sc.name] = res
    return out
