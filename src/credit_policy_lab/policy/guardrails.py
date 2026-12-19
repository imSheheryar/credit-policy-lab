"""Abstain / drift guardrails that sit in front of any uplift policy.

An account x action pair is *eligible* only if ALL of the following hold (otherwise the account is
held at its current limit, i.e. the policy abstains):

1. **Overlap**: the logged propensity for that action is >= ``min_propensity`` (no support, no
   recommendation; also the condition that keeps importance weights bounded).
2. **Confident positive uplift**: the lower 95% bound of the DR-Learner CATE is > 0 (margin floor;
   "CATE CI crosses zero" is an explicit abstain trigger).
3. **Risk ceiling**: the calibrated 90-day PD is <= ``max_pd_risk``.
4. **Drift**: per-cycle PSI of monitored features vs. the training window must stay below
   ``psi_threshold``. A cycle whose PSI breaches the threshold freezes non-hold actions for that
   entire cycle (a macro shock means the CATE model was fitted on a different world).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_policy_lab.simulator.constants import A_CLI, A_PROMO, N_ACTIONS

DRIFT_FEATURES = ["bureau_score", "utilization", "credit_limit", "spend_30d", "dpd_months", "tenure_months"]


def psi(base: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index with base-quantile bins (monotone-invariant to scale)."""
    base = np.asarray(base, float)
    cur = np.asarray(cur, float)
    edges = np.unique(np.quantile(base, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pb = np.histogram(base, bins=edges)[0] / len(base)
    pc = np.histogram(cur, bins=edges)[0] / max(len(cur), 1)
    eps = 1e-4
    pb, pc = np.clip(pb, eps, None), np.clip(pc, eps, None)
    return float(np.sum((pc - pb) * np.log(pc / pb)))


def psi_table(base_df: pd.DataFrame, score_df: pd.DataFrame, features: list[str] | None = None,
              month_col: str = "decision_month", month: int | None = None) -> pd.DataFrame:
    feats = features or DRIFT_FEATURES
    rows = []
    cur = score_df if month is None else score_df[score_df[month_col] == month]
    for f in feats:
        rows.append({"feature": f, "month": month if month is not None else "all", "psi": psi(base_df[f], cur[f])})
    return pd.DataFrame(rows)


def drift_months(train_df: pd.DataFrame, score_df: pd.DataFrame, alert: float, warn: float = 0.1,
                 month_col: str = "decision_month", features: list[str] | None = None,
                 history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Month-over-month PSI per decision cycle.

    The reference for cycle ``m`` is the previous cycle's feature distribution (``history``
    first, then ``score_df`` itself), falling back to the training window when no previous
    cycle exists. A rolling reference ignores slow, expected movement (e.g. limits growing and
    utilisation drifting down after CLI campaigns) and reacts to *shocks* such as the month-10
    macro event. The first month is compared with the training window.
    """
    feats = features or DRIFT_FEATURES
    hist = history if history is not None else score_df.iloc[0:0]
    rows = []
    for m in sorted(score_df[month_col].unique()):
        cur = score_df[score_df[month_col] == m]
        prev = hist[hist[month_col] == m - 1]
        if prev.empty:
            prev = score_df[score_df[month_col] == m - 1]
        ref, ref_name = (prev, f"cycle {int(m) - 1}") if len(prev) else (train_df, "train")
        vals = {f: psi(ref[f], cur[f]) for f in feats}
        mx_f = max(vals, key=vals.get)  # type: ignore[arg-type]
        rows.append(
            {"decision_month": int(m), "reference": ref_name, "max_psi": vals[mx_f], "max_psi_feature": mx_f,
             "status": "alert" if vals[mx_f] > alert else ("warn" if vals[mx_f] > warn else "ok"), **{f"psi_{f}": v for f, v in vals.items()}}
        )
    return pd.DataFrame(rows)


def guardrail_masks(
    df: pd.DataFrame,
    e: np.ndarray,
    cate_lo: np.ndarray,
    pd_hat: np.ndarray,
    min_propensity: float,
    max_pd_risk: float,
    frozen_months: set[int] | None = None,
    month_col: str = "decision_month",
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return (eligible (n,3) bool, reason flags (n, k) DataFrame)."""
    n = len(df)
    eligible = np.ones((n, N_ACTIONS), dtype=bool)
    reasons = pd.DataFrame(index=np.arange(n))
    risk_bad = pd_hat > max_pd_risk
    frozen = np.zeros(n, dtype=bool)
    if frozen_months:
        frozen = df[month_col].isin(list(frozen_months)).to_numpy()
    reasons["abstain_risk_pd"] = risk_bad
    reasons["abstain_drift"] = frozen
    for a, name in ((A_CLI, "cli"), (A_PROMO, "promo")):
        no_overlap = e[:, a] < min_propensity
        no_ci = cate_lo[:, a] <= 0.0
        reasons[f"abstain_overlap_{name}"] = no_overlap
        reasons[f"abstain_cate_ci_{name}"] = no_ci
        eligible[:, a] = ~(risk_bad | frozen | no_overlap | no_ci)
    reasons["eligible_any"] = eligible[:, 1:].any(axis=1)
    return eligible, reasons
