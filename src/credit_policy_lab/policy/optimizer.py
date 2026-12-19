"""Constrained portfolio allocation: maximise expected incremental risk-adjusted profit.

Decision problem (per cycle, accounts i, actions a in {CLI, promo}; hold is the default):

    max_x  sum_i sum_a  v_ia * x_ia
    s.t.   sum_a x_ia <= 1                                   for every account   (one action per account)
           sum_{i in m} sum_a x_ia <= capacity_share * n_m   for every cycle m   (underwriting capacity)
           sum_{i in m} x_i,promo <= promo_share * n_m       for every cycle m   (promo budget)
           sum_{i in m} sum_a x_ia * dEL_ia <= loss_budget_m for every cycle m   (incremental credit-loss budget)

where ``v_ia`` is the estimated incremental profit CATE (optionally the pessimistic lower confidence
bound) and ``dEL_ia`` is the *incremental* expected loss of offering a vs holding:

    dEL_ia = LGD * [ PD_hat(a|x_i) * EAD_hat(a|x_i) - PD_hat(0|x_i) * EAD_hat(0|x_i) ]

The portfolio loss-rate cap (2.2%, the horizon of the PD90 / expected-loss model) is converted to a
per-cycle incremental budget on hold-baseline exposure:
``loss_budget_m = max(0, cap * sum EAD_hold - sum EL_hold)``. Losses a policy *reduces* are not
credited to the budget (conservative).

Two solvers, both returning feasible integer allocations:

* ``linprog`` (HiGHS, sparse constraints): the reference LP relaxation, used up to ``max_lp_rows``.
* ``dual-decomposition``: the LP is decomposed by month into per-account "pick your best reduced
  value" sub-problems coupled only by 3 dual prices per month (capacity, promo, loss). We minimise
  the convex piecewise-linear dual with L-BFGS-B (analytic subgradients); strong duality makes the
  dual value an upper bound on the LP optimum, which is reported as the duality gap after rounding.
  This scales to 100k+ accounts in seconds and mirrors how banks price scarce capacity.

Rounding is a deterministic greedy pass ordered by reduced value that re-checks every constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog, minimize

from credit_policy_lab.simulator.constants import A_CLI, A_HOLD, A_PROMO, N_ACTIONS

CLI_EAD_MULT = 1.15  # a CLI raises the credit limit, hence exposure headroom, by 15%


@dataclass
class Allocation:
    action: np.ndarray              # (n,) int
    x_lp: np.ndarray                # (n, 3) LP relaxation / price-based selection
    lp_objective: float             # LP optimum or tight dual upper bound
    rounded_objective: float
    binding: dict[str, float] = field(default_factory=dict)  # price > 0 => constraint binds (dual path)
    solver: str = "linprog"
    duality_gap: float = 0.0


def ead_proxy(df: pd.DataFrame) -> np.ndarray:
    """Decision-time exposure proxy: revolving balance + half of 30-day spend (matches DGP EAD)."""
    return df["statement_balance"].to_numpy(float) + 0.5 * df["spend_30d"].to_numpy(float)


def incremental_expected_loss(df: pd.DataFrame, pd_hat: np.ndarray, cate_default: np.ndarray, lgd: float) -> np.ndarray:
    """(n, 3) incremental 90-day expected loss per action vs hold; hold column = 0."""
    ead0 = ead_proxy(df)
    mult = np.array([1.0, CLI_EAD_MULT, 1.0])
    el_hold = pd_hat * lgd * ead0
    out = np.zeros((len(df), N_ACTIONS))
    for a in (A_CLI, A_PROMO):
        pd_a = np.clip(pd_hat + cate_default[:, a], 1e-6, 0.99)
        out[:, a] = pd_a * lgd * ead0 * mult[a] - el_hold
    return out


def loss_budget_per_month(df: pd.DataFrame, pd_hat: np.ndarray, lgd: float, loss_cap: float,
                          month_col: str = "decision_month") -> dict[int, float]:
    """Incremental 90-day expected-loss budget per cycle (cap on EL / hold-baseline exposure)."""
    ead0 = ead_proxy(df)
    el_hold = pd_hat * lgd * ead0
    out = {}
    for m, idx in df.groupby(month_col).indices.items():
        out[int(m)] = float(max(0.0, loss_cap * ead0[idx].sum() - el_hold[idx].sum()))
    return out


def _allowed_arrays(values, delta_el, eligible, margin_floor):
    """Reduced (n, 2) arrays [CLI, promo]: value -inf where not allowed / below margin floor."""
    allowed = np.zeros((len(values), N_ACTIONS), dtype=bool)
    for a in (A_CLI, A_PROMO):
        allowed[:, a] = eligible[:, a] & (values[:, a] > margin_floor)
    v = np.where(allowed[:, 1:], values[:, 1:], -np.inf)
    d = np.where(allowed[:, 1:], np.maximum(0.0, delta_el[:, 1:]), 0.0)
    return allowed, v, d


def _greedy_round(months: np.ndarray, gains: np.ndarray, d: np.ndarray, promo_left: dict, loss_left: dict,
                  cap_left: dict) -> np.ndarray:
    n = len(gains)
    action = np.full(n, A_HOLD, dtype=int)
    order = np.argsort(-np.nan_to_num(gains.max(axis=1), nan=0.0, neginf=0.0))
    for i in order:
        k = int(np.argmax(gains[i]))
        g = gains[i, k]
        if not np.isfinite(g) or g <= 0:
            break
        a = A_CLI if k == 0 else A_PROMO
        m = int(months[i])
        if (a == A_PROMO and promo_left[m] < 1) or cap_left[m] < 1 or d[i, k] > loss_left[m]:
            continue
        action[i] = a
        if a == A_PROMO:
            promo_left[m] -= 1
        cap_left[m] -= 1
        loss_left[m] -= d[i, k]
    return action


def optimize_allocation(
    df: pd.DataFrame,
    values: np.ndarray,          # (n, 3) CATE profit (point or pessimistic); hold column ignored
    delta_el: np.ndarray,        # (n, 3) incremental EL
    eligible: np.ndarray,        # (n, 3) bool: action allowed by guardrails
    loss_budget: dict[int, float],
    promo_share: float,
    month_col: str = "decision_month",
    margin_floor: float = 0.0,
    capacity_share: float | None = None,
    max_lp_rows: int = 25_000,
) -> Allocation:
    if len(df) > max_lp_rows:
        return optimize_allocation_dual(df, values, delta_el, eligible, loss_budget, promo_share, month_col,
                                        margin_floor, capacity_share)
    return optimize_allocation_linprog(df, values, delta_el, eligible, loss_budget, promo_share, month_col,
                                       margin_floor, capacity_share)


# ------------------------------------------------------------------------------------------ HiGHS
def optimize_allocation_linprog(df, values, delta_el, eligible, loss_budget, promo_share, month_col="decision_month",
                                margin_floor=0.0, capacity_share=None) -> Allocation:
    n = len(df)
    months = df[month_col].to_numpy()
    uniq = np.unique(months)
    nv = 2 * n  # variables x_{i,CLI}, x_{i,promo}
    allowed, _, _ = _allowed_arrays(values, delta_el, eligible, margin_floor)
    allowed_flat = np.stack([allowed[:, A_CLI], allowed[:, A_PROMO]], axis=1).ravel()
    c = -np.where(allowed_flat, np.stack([values[:, A_CLI], values[:, A_PROMO]], axis=1).ravel(), 0.0)

    # sparse constraint blocks (dense would be O(n^2) memory)
    blocks = [sparse.csr_matrix((np.ones(2 * n), (np.arange(2 * n) // 2, np.arange(2 * n))), shape=(n, nv))]
    b_ub = [np.ones(n)]
    for m in uniq:
        idx = np.flatnonzero(months == m)
        nm = len(idx)
        blocks.append(sparse.csr_matrix((np.ones(len(idx)), (np.zeros(len(idx), int), 2 * idx + 1)), shape=(1, nv)))
        b_ub.append(np.array([promo_share * nm]))
        if capacity_share is not None:
            cc = np.empty(2 * len(idx), int)
            cc[0::2], cc[1::2] = 2 * idx, 2 * idx + 1
            blocks.append(sparse.csr_matrix((np.ones(2 * len(idx)), (np.zeros(2 * len(idx), int), cc)), shape=(1, nv)))
            b_ub.append(np.array([capacity_share * nm]))
        w = np.concatenate([np.maximum(0.0, delta_el[idx, A_CLI]), np.maximum(0.0, delta_el[idx, A_PROMO])])
        nz = w > 0
        cols = np.concatenate([2 * idx, 2 * idx + 1])[nz]
        blocks.append(sparse.csr_matrix((w[nz], (np.zeros(int(nz.sum()), int), cols)), shape=(1, nv)))
        b_ub.append(np.array([loss_budget.get(int(m), 0.0)]))
    res = linprog(c, A_ub=sparse.vstack(blocks, format="csr"), b_ub=np.concatenate(b_ub),
                  bounds=[(0.0, 1.0)] * nv, method="highs")
    if not res.success:  # pragma: no cover
        return Allocation(action=np.zeros(n, dtype=int), x_lp=np.zeros((n, N_ACTIONS)), lp_objective=np.nan,
                          rounded_objective=0.0, binding={"status": -1})
    x = res.x.reshape(n, 2)
    gains = x * np.stack([values[:, A_CLI], values[:, A_PROMO]], axis=1)
    promo_left = {int(m): promo_share * int((months == m).sum()) for m in uniq}
    loss_left = {int(m): loss_budget.get(int(m), 0.0) for m in uniq}
    cap_left = {int(m): (capacity_share if capacity_share is not None else np.inf) * int((months == m).sum()) for m in uniq}
    d = np.where(allowed[:, 1:], np.maximum(0.0, delta_el[:, 1:]), 0.0)
    action = _greedy_round(months, gains, d, promo_left, loss_left, cap_left)
    rounded = float(values[np.arange(n), action].sum())
    upper = float(-res.fun)
    binding = {}
    for m in uniq:
        binding[f"promo_{m}"] = promo_left[int(m)] / max(promo_share * int((months == m).sum()), 1e-9)
        binding[f"loss_{m}"] = loss_left[int(m)] / max(loss_budget.get(int(m), 0.0), 1e-9)
        if capacity_share is not None:
            binding[f"cap_{m}"] = cap_left[int(m)] / max(capacity_share * int((months == m).sum()), 1e-9)
    x_full = np.zeros((n, N_ACTIONS))
    x_full[:, 1:] = x
    return Allocation(action=action, x_lp=x_full, lp_objective=upper, rounded_objective=rounded, binding=binding,
                      solver="linprog", duality_gap=float((upper - rounded) / upper) if upper > 0 else 0.0)


# --------------------------------------------------------------------------- dual price decomposition
def optimize_allocation_dual(df, values, delta_el, eligible, loss_budget, promo_share, month_col="decision_month",
                             margin_floor=0.0, capacity_share=None, max_iter: int = 500) -> Allocation:
    """Minimise the LP dual over per-month prices (alpha: capacity, beta: promo, gamma: loss).

    Each account independently picks the action with maximal reduced value
    r_ia = v_ia - alpha_m - beta_m * 1{a=promo} - gamma_m * dEL_ia. Any price vector is dual-feasible,
    so the dual value F(theta) upper-bounds the LP optimum; L-BFGS-B minimises it using analytic
    subgradients. Prices are converted to a feasible integer allocation by greedy rounding.
    """
    months = df[month_col].to_numpy()
    uniq = np.unique(months)
    mi = {int(m): k for k, m in enumerate(uniq)}
    m_idx = np.array([mi[int(m)] for m in months])
    n, nm = len(df), len(uniq)
    allowed, v, d = _allowed_arrays(values, delta_el, eligible, margin_floor)
    cap = np.array([(capacity_share if capacity_share is not None else np.inf) * int((months == m).sum()) for m in uniq])
    has_cap = bool(np.isfinite(cap).all())
    cap_term = np.where(np.isfinite(cap), cap, 0.0)
    promo_cap = np.array([promo_share * int((months == m).sum()) for m in uniq])
    loss_cap = np.array([loss_budget.get(int(m), 0.0) for m in uniq])
    month_sum = sparse.csr_matrix((np.ones(n), (m_idx, np.arange(n))), shape=(nm, n))
    beta_penalty = np.array([0.0, 1.0])  # applies to the promo column only

    def reduced(theta):
        alpha, beta, gamma = theta[:nm], theta[nm:2 * nm], theta[2 * nm:]
        return v - alpha[m_idx][:, None] - gamma[m_idx][:, None] * d - beta[m_idx][:, None] * beta_penalty[None, :]

    def dual(theta):
        alpha, beta, gamma = theta[:nm], theta[nm:2 * nm], theta[2 * nm:]
        r = reduced(theta)
        best = r.max(axis=1)
        take = best > 0
        obj = float(np.maximum(best, 0.0).sum() + (alpha * cap_term).sum() + (beta * promo_cap).sum() + (gamma * loss_cap).sum())
        k = r.argmax(axis=1)
        grad = np.concatenate([
            (cap_term - month_sum @ take.astype(float)) if has_cap else np.zeros(nm),
            promo_cap - month_sum @ (take & (k == 1)).astype(float),
            loss_cap - month_sum @ np.where(take, d[np.arange(n), k], 0.0),
        ])
        return obj, grad

    best = None
    for scale in (0.0, 0.05, 0.3, 1.0, 4.0):
        res = minimize(dual, np.full(3 * nm, scale), jac=True, method="L-BFGS-B", bounds=[(0, None)] * (3 * nm),
                       options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    r = reduced(best.x)
    promo_left = {int(m): float(promo_cap[k]) for k, m in enumerate(uniq)}
    loss_left = {int(m): float(loss_cap[k]) for k, m in enumerate(uniq)}
    cap_left = {int(m): float(cap[k]) if np.isfinite(cap[k]) else np.inf for k, m in enumerate(uniq)}
    action = _greedy_round(months, r, d, promo_left, loss_left, cap_left)
    rounded = float(values[np.arange(n), action].sum())
    upper = float(best.fun)
    x_full = np.zeros((n, N_ACTIONS))
    k_best = r.argmax(axis=1)
    take = r.max(axis=1) > 0
    x_full[take, k_best[take] + 1] = 1.0
    theta = best.x
    binding = {}
    for k, m in enumerate(uniq):
        binding[f"promo_{m}"] = float(theta[nm + k])
        binding[f"loss_{m}"] = float(theta[2 * nm + k])
        if has_cap:
            binding[f"cap_{m}"] = float(theta[k])
    return Allocation(action=action, x_lp=x_full, lp_objective=upper, rounded_objective=rounded, binding=binding,
                      solver="dual-decomposition", duality_gap=float((upper - rounded) / upper) if upper > 0 else 0.0)
