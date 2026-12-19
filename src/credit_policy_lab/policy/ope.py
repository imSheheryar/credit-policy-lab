"""Off-policy evaluation of deterministic or stochastic target policies from logged bandit data.

Notation (one row = one account x decision month):

* ``a``: logged action (0 = hold, 1 = CLI +15%, 2 = promo APR)
* ``y``: realised risk-adjusted profit (cash margin - expected credit loss)
* ``e(a|x)``: logged (behaviour) propensity, estimated out-of-fold on train, full model on test
* ``pi(a|x)``: target policy (one-hot for deterministic policies)
* ``mu(a|x)``: outcome regression fitted on train data

Estimators (per account-month value, i.e. E[Y under pi]):

* IPW  : (1/n) sum_i pi(a_i|x_i)/e(a_i|x_i) * y_i
* SNIS : sum_i w_i y_i / sum_i w_i                    (self-normalised, lower variance, slightly biased)
* DR   : (1/n) sum_i [ sum_a pi(a|x_i) mu(a|x_i) + w_i (y_i - mu(a_i|x_i)) ]

Weights are clipped at ``1 / min_propensity`` (overlap floor) and optionally trimmed above the
``trim_q`` quantile. ``n_eff`` (Kish effective sample size) is always reported: an OPE estimate
computed from 100k rows with n_eff = 400 should not be trusted at face value, and reviewers
should see that number next to every point estimate.

When ``baseline_pi`` is given (the all-hold policy), every estimator is reported as the
*incremental* value ``V(pi) - V(baseline)``. Each estimator is consistent for its own target,
so the difference of two consistent estimators is consistent for the difference, and the
common profit level (and its OLS/DR approximation error) cancels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from credit_policy_lab.simulator.constants import N_ACTIONS


@dataclass
class OPEResult:
    ipw: float
    snis: float
    dr: float
    ipw_ci: tuple[float, float]
    snis_ci: tuple[float, float]
    dr_ci: tuple[float, float]
    n: int
    n_eff: float
    ess_ratio: float
    w_max: float
    n_trimmed: int
    action_shares: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "ipw": self.ipw, "snis": self.snis, "dr": self.dr,
            "ipw_lo": self.ipw_ci[0], "ipw_hi": self.ipw_ci[1],
            "snis_lo": self.snis_ci[0], "snis_hi": self.snis_ci[1],
            "dr_lo": self.dr_ci[0], "dr_hi": self.dr_ci[1],
            "n": self.n, "n_eff": self.n_eff, "ess_ratio": self.ess_ratio,
            "w_max": self.w_max, "n_trimmed": self.n_trimmed,
            **{f"share_{k}": v for k, v in self.action_shares.items()},
        }


def importance_weights(pi: np.ndarray, e: np.ndarray, a: np.ndarray, clip: float = 50.0, trim_q: float | None = 0.99) -> np.ndarray:
    """w_i = pi(a_i|x_i) / e(a_i|x_i), clipped and trimmed. Zero for trimmed rows (dropped, not reweighted)."""
    n = len(a)
    w = pi[np.arange(n), a] / np.clip(e[np.arange(n), a], 1e-9, None)
    w = np.minimum(w, clip)
    if trim_q is not None and n > 0:
        thr = np.quantile(w, trim_q)
        w = np.where(w > thr, 0.0, w)
    return w


def _kish(w: np.ndarray) -> tuple[float, float]:
    s1, s2 = w.sum(), (w**2).sum()
    n_eff = float(s1**2 / s2) if s2 > 0 else 0.0
    return n_eff, float(n_eff / len(w))


def _point_estimates(w: np.ndarray, y: np.ndarray, dr_scores: np.ndarray) -> tuple[float, float, float]:
    n = len(y)
    ipw = float((w * y).sum() / n)
    denom = w.sum()
    snis = float((w * y).sum() / denom) if denom > 0 else np.nan
    dr = float(dr_scores.mean())
    return ipw, snis, dr


def evaluate_policy(
    y: np.ndarray,
    a: np.ndarray,
    e: np.ndarray,
    pi: np.ndarray,
    mu: np.ndarray,
    strata: np.ndarray | None = None,
    n_boot: int = 200,
    seed: int = 0,
    clip: float = 50.0,
    trim_q: float | None = 0.99,
    action_names: tuple[str, ...] = ("hold", "cli", "promo"),
    baseline_pi: np.ndarray | None = None,
) -> OPEResult:
    """Full OPE report for one target policy, with stratified percentile bootstrap CIs."""
    n = len(y)
    idx = np.arange(n)
    w = importance_weights(pi, e, a, clip=clip, trim_q=trim_q)
    mu_logged = mu[idx, a]
    mu_pi = (pi * mu).sum(axis=1)
    dr_scores = mu_pi + w * (y - mu_logged)
    if baseline_pi is not None:
        w_b = importance_weights(baseline_pi, e, a, clip=clip, trim_q=trim_q)
        dr_scores = dr_scores - ((baseline_pi * mu).sum(axis=1) + w_b * (y - mu_logged))
        w_ipw = w - w_b
        ipw, _, _ = _point_estimates(w_ipw, y, dr_scores)
        den_p, den_b = w.sum(), w_b.sum()
        snis = float(((w * y).sum() / den_p - (w_b * y).sum() / den_b) if den_p > 0 and den_b > 0 else np.nan)
        dr = float(dr_scores.mean())
    else:
        w_ipw = w
        ipw, snis, dr = _point_estimates(w, y, dr_scores)

    n_eff, ess = _kish(w)

    strata = np.zeros(n, dtype=int) if strata is None else strata
    rng = np.random.default_rng(seed)
    boot = np.zeros((n_boot, 3))
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for b in range(n_boot):
        take = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        if baseline_pi is not None:
            wt, wbt = w[take], w_b[take]
            sp, sb = wt.sum(), wbt.sum()
            boot[b] = ((w_ipw[take] * y[take]).mean(),
                       ((wt * y[take]).sum() / sp - (wbt * y[take]).sum() / sb) if sp > 0 and sb > 0 else np.nan,
                       dr_scores[take].mean())
        else:
            boot[b] = _point_estimates(w[take], y[take], dr_scores[take])

    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    shares = {action_names[k]: float(pi[:, k].mean()) for k in range(N_ACTIONS)}
    return OPEResult(
        ipw=ipw, snis=snis, dr=dr,
        ipw_ci=(float(lo[0]), float(hi[0])), snis_ci=(float(lo[1]), float(hi[1])), dr_ci=(float(lo[2]), float(hi[2])),
        n=n, n_eff=n_eff, ess_ratio=ess, w_max=float(w.max()), n_trimmed=int((w == 0).sum()),
        action_shares=shares,
    )


def deterministic_policy(values: np.ndarray, eligible: np.ndarray | None = None) -> np.ndarray:
    """One-hot policy that picks argmax value per row, restricted to eligible actions (default hold)."""
    n = len(values)
    vals = np.array(values, dtype=float, copy=True)
    vals[:, 0] = 0.0
    if eligible is not None:
        vals = np.where(eligible, vals, -np.inf)
        vals[:, 0] = 0.0  # hold is always allowed
    best = vals.argmax(axis=1)
    pi = np.zeros((n, N_ACTIONS))
    pi[np.arange(n), best] = 1.0
    return pi


def one_hot(a: np.ndarray) -> np.ndarray:
    pi = np.zeros((len(a), N_ACTIONS))
    pi[np.arange(len(a)), a] = 1.0
    return pi
