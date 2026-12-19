"""Future-leakage and overlap diagnostics.

* ``assert_point_in_time`` verifies the feature contract on the materialised mart.
* ``poison_future_data`` rewrites every row at/after a cutoff month with scrambled values,
  which lets a test prove that features for earlier decisions are bit-identical.
* ``overlap_table`` reports treatment rates by observed slice, exposing zero-overlap regions
  created by historical blackout rules.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUTCOME_COLUMNS = (
    "spend_next_30d",
    "revolving_balance_next_30d",
    "exposure_next_30d",
    "interest_income",
    "interchange",
    "funding_cost",
    "promo_fee",
    "fraud_loss",
    "cash_margin",
    "default_next_30d",
    "default_90d",
    "offer_action",
    "applied_action",
    "granted_flag",
    "split",
)


def assert_point_in_time(features: pd.DataFrame) -> None:
    bad = features[features["latest_snapshot_month"] >= features["decision_month"]]
    assert bad.empty, f"Point-in-time violation on {len(bad)} rows (snapshot >= decision month)"
    stale = features[features["latest_snapshot_month"] != features["decision_month"] - 1]
    assert stale.empty, f"{len(stale)} rows do not use the latest available snapshot"


def assert_no_outcome_columns(features: pd.DataFrame) -> None:
    leaked = [c for c in OUTCOME_COLUMNS if c in features.columns]
    assert not leaked, f"Outcome/decision columns leaked into feature table: {leaked}"


def copy_warehouse(src: Path, dst: Path) -> None:
    src, dst = Path(src), Path(dst)
    if dst.exists():
        dst.unlink()
    con = duckdb.connect(str(dst))
    con.execute(f"ATTACH '{src}' AS src (READ_ONLY)")
    for schema in ("raw", "gt"):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        tables = con.execute(
            "select table_name from information_schema.tables where table_schema = ?", [schema]
        ).fetchall()
        for (t,) in tables:
            con.execute(f"CREATE TABLE {schema}.{t} AS SELECT * FROM src.{schema}.{t}")
    con.execute("DETACH src")
    con.close()


def poison_future_data(db_path: Path, cutoff_month: int, seed: int = 0) -> None:
    """Scramble every raw row that belongs to a month >= cutoff_month.

    Snapshots are re-assigned to the wrong accounts and their numeric values are multiplied by
    large random factors; decisions and outcomes for later months are shuffled across accounts.
    """
    rng = np.random.default_rng(seed)
    con = duckdb.connect(str(Path(db_path)))

    snap = con.execute("select * from raw.snapshots where snapshot_month >= ?", [cutoff_month]).fetchdf()
    ids = snap["account_id"].to_numpy().copy()
    rng.shuffle(ids)
    snap["account_id"] = ids
    num_cols = [c for c in snap.columns if c not in ("snapshot_month", "account_id", "promo_active")]
    snap[num_cols] = snap[num_cols] * rng.uniform(2.0, 5.0, size=(1, len(num_cols)))
    con.execute("delete from raw.snapshots where snapshot_month >= ?", [cutoff_month])
    con.register("snap", snap)
    con.execute("insert into raw.snapshots select * from snap")
    con.unregister("snap")

    for tbl in ("decisions", "outcomes"):
        df = con.execute(f"select * from raw.{tbl} where decision_month >= ?", [cutoff_month]).fetchdf()
        ids = df["account_id"].to_numpy().copy()
        rng.shuffle(ids)
        df["account_id"] = ids
        num_cols = [c for c in df.columns if c not in ("decision_month", "account_id", "split")]
        df[num_cols] = df[num_cols] * rng.uniform(0.1, 5.0, size=(1, len(num_cols)))
        con.execute(f"delete from raw.{tbl} where decision_month >= ?", [cutoff_month])
        con.register("dfp", df)
        con.execute(f"insert into raw.{tbl} select * from dfp")
        con.unregister("dfp")
    con.close()


def overlap_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Raw treatment rates by bureau-score and utilization slice (no adjustment)."""
    df = panel.copy()
    df["score_bin"] = pd.cut(
        df["bureau_score"],
        [0, 560, 600, 640, 680, 720, 760, 900],
        right=False,
        labels=["<560", "560-600", "600-640", "640-680", "680-720", "720-760", "760+"],
    )
    df["util_bin"] = pd.cut(
        df["utilization"],
        [-0.001, 0.1, 0.3, 0.5, 0.75, 0.99],
        labels=["0-0.1", "0.1-0.3", "0.3-0.5", "0.5-0.75", "0.75+"],
    )
    tab = (
        df.groupby(["score_bin", "util_bin"], observed=True)
        .agg(
            n=("applied_action", "size"),
            cli_rate=("applied_action", lambda x: float((x == 1).mean())),
            promo_rate=("applied_action", lambda x: float((x == 2).mean())),
            hold_rate=("applied_action", lambda x: float((x == 0).mean())),
        )
        .reset_index()
    )
    return tab


def flag_zero_overlap_slices(tab: pd.DataFrame, min_rate: float = 0.005, min_n: int = 200) -> pd.DataFrame:
    tab = tab.copy()
    tab["cli_overlap_fail"] = (tab["cli_rate"] < min_rate) & (tab["n"] >= min_n)
    tab["promo_overlap_fail"] = (tab["promo_rate"] < min_rate) & (tab["n"] >= min_n)
    return tab
