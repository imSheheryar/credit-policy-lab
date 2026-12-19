"""Load the model panel and define the model input contract."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from credit_policy_lab.simulator.constants import A_CLI, A_HOLD, A_PROMO

# Only point-in-time features produced by dbt may appear here. Outcome and decision columns
# are forbidden (enforced by tests/test_leakage.py).
FEATURES: list[str] = [
    "bureau_score",
    "log_credit_limit",
    "credit_limit",
    "statement_balance",
    "balance_to_limit",
    "utilization",
    "headroom",
    "spend_30d",
    "spend_to_limit",
    "payment_30d",
    "dpd_months",
    "promo_active",
    "promo_months_remaining",
    "tenure_months",
    "tenure_months_at_open",
    "age",
    "household_member",
    "spend_3m_avg",
    "spend_trend",
    "util_3m_avg",
    "pay_ratio_3m",
    "max_dpd_6m",
    "dpd_count_6m",
    "promo_months_6m",
    "score_change_3m",
    "util_trend_6m",
    "cli_count_12m",
    "decision_month",
]

# Inputs that models may actually see. ``decision_month`` is a point-in-time contract column used
# for parity checks and splits, NOT a customer attribute: tree ensembles would split on calendar
# months of the training window and silently break when scoring future months (they cannot
# extrapolate). Keeping it out of model inputs is the production-correct choice.
MODEL_FEATURES: list[str] = [f for f in FEATURES if f != "decision_month"]


def load_panel(db_path: Path) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute("select * from analytics_marts.model_panel").fetchdf()
    con.close()
    df["household_member"] = df["household_member"].astype(int)
    df["promo_active"] = df["promo_active"].astype(int)
    df["decision_month"] = df["decision_month"].astype(int)
    for c in FEATURES:
        df[c] = df[c].astype(float)
    return df


def split_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return df[MODEL_FEATURES].to_numpy(dtype=float), df["applied_action"].to_numpy(dtype=int), df.index.to_numpy()


def add_risk_adjusted_profit(df: pd.DataFrame, pd_hat: np.ndarray, lgd: float) -> pd.DataFrame:
    """Y = realised cash margin - expected credit loss at the calibrated PD.

    This is the business outcome for CATE estimation: incremental 30-day risk-adjusted profit.
    """
    df = df.copy()
    df["pd_hat"] = pd_hat
    df["expected_loss_hat"] = df_hat_el(df, lgd)
    df["profit_riskadj"] = df["cash_margin"] - df["expected_loss_hat"]
    return df


def df_hat_el(df: pd.DataFrame, lgd: float) -> np.ndarray:
    return df["pd_hat"].to_numpy() * df["exposure_next_30d"].to_numpy() * lgd


ACTION_LABELS = {A_HOLD: "hold_limit", A_CLI: "cli_plus_15pct", A_PROMO: "promo_apr_6m"}
