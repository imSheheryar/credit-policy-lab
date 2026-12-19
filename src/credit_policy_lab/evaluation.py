"""Ground-truth utilities (simulator-only): load true potential outcomes and join them to the panel.

Used exclusively for evaluation: estimator bias, PEHE, overlap-region errors, policy regret.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from credit_policy_lab.simulator.constants import A_CLI, A_HOLD, A_PROMO, N_ACTIONS


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c if isinstance(c, str) else "_".join(str(x) for x in c if x not in ("", None)) for c in df.columns]
    return df


def load_gt(warehouse: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(warehouse), read_only=True)
    po = con.execute("select * from gt.gt_potential_outcomes").fetchdf()
    prop = con.execute("select * from gt.gt_logging_propensity").fetchdf()
    acc = con.execute("select * from gt.gt_accounts").fetchdf()
    con.close()
    return po, prop, acc


def pivot_po(po: pd.DataFrame, values: tuple[str, ...] = ("spend", "profit", "pd90", "ead", "el", "cash_margin")) -> pd.DataFrame:
    w = po.pivot_table(index=["account_id", "decision_month"], columns="action", values=list(values)).reset_index()
    w = _flatten_columns(w)
    return w


def attach_truth(panel: pd.DataFrame, warehouse: Path) -> pd.DataFrame:
    po, prop, acc = load_gt(warehouse)
    w = pivot_po(po)
    df = panel.merge(w, on=["account_id", "decision_month"], how="left")
    df = df.merge(prop, on=["account_id", "decision_month"], how="left")
    df = df.merge(acc, on="account_id", how="left")
    for a in range(N_ACTIONS):
        df[f"true_tau_profit_{a}"] = df[f"profit_{a}"] - df[f"profit_{A_HOLD}"]
        df[f"true_tau_spend_{a}"] = df[f"spend_{a}"] - df[f"spend_{A_HOLD}"]
        df[f"true_tau_pd90_{a}"] = df[f"pd90_{a}"] - df[f"pd90_{A_HOLD}"]
    df["min_true_e"] = df[["true_e_hold", "true_e_cli", "true_e_promo"]].min(axis=1)
    return df


def true_cate_matrix(df: pd.DataFrame, outcome: str) -> np.ndarray:
    return np.stack([np.zeros(len(df))] + [df[f"true_tau_{outcome}_{a}"].to_numpy() for a in (A_CLI, A_PROMO)], axis=1)


def cate_error(pred: np.ndarray, true: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """Bias and PEHE for each action (hold column excluded)."""
    out = {}
    for a in (A_CLI, A_PROMO):
        e = pred[:, a] - true[:, a]
        m = np.ones(len(e), bool) if mask is None else mask
        out[f"bias_action_{a}"] = float(e[m].mean())
        out[f"pehe_action_{a}"] = float(np.sqrt((e[m] ** 2).mean()))
        out[f"corr_action_{a}"] = float(np.corrcoef(pred[m, a], true[m, a])[0, 1])
    out["mean_true_cli"] = float(true[:, A_CLI].mean())
    out["mean_true_promo"] = float(true[:, A_PROMO].mean())
    return out


def weighted_rank_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    rx, ry = rankdata(x), rankdata(y)
    mx = np.average(rx, weights=w)
    my = np.average(ry, weights=w)
    cov = np.average((rx - mx) * (ry - my), weights=w)
    vx = np.average((rx - mx) ** 2, weights=w)
    vy = np.average((ry - my) ** 2, weights=w)
    return float(cov / np.sqrt(vx * vy))


def cell_metrics(pred: np.ndarray, true_cell: np.ndarray, w: np.ndarray, a: int, n_bins: int = 5) -> tuple[dict, pd.DataFrame]:
    """Heterogeneity recovery at the covariate-cell level, weighted by cell size.

    * weighted Spearman rank correlation between predicted and true cell CATE
    * weighted PEHE (root weighted MSE)
    * calibration table: mean predicted vs true CATE by predicted-effect quantile
    """
    p, t = pred[:, a], true_cell[:, a]
    err = p - t
    res = {
        "weighted_spearman": weighted_rank_corr(p, t, w),
        "weighted_pehe": float(np.sqrt(np.average(err**2, weights=w))),
        "weighted_bias": float(np.average(err, weights=w)),
        "share_positive_true": float(np.average(t > 0, weights=w)),
        "share_positive_pred": float(np.average(p > 0, weights=w)),
    }
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    q[0] -= 1e-9
    bins = np.clip(np.digitize(p, q[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.sum() == 0:
            continue
        rows.append(
            {
                "decile": b + 1,
                "n": int(m.sum()),
                "pred_cate": float(np.average(p[m], weights=w[m])),
                "true_cate": float(np.average(t[m], weights=w[m])),
            }
        )
    return res, pd.DataFrame(rows)
