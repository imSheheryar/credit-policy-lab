"""Load simulator outputs into the DuckDB warehouse (raw + ground-truth schemas)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from credit_policy_lab.config import ROOT
from credit_policy_lab.simulator.engine import SimResult

RAW_TABLES = ("accounts", "snapshots", "decisions", "outcomes", "monthly_summary")
GT_TABLES = ("gt_accounts", "gt_potential_outcomes", "gt_logging_propensity")


def write_raw(result: SimResult, db_path: Path, save_parquet: bool = True) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_dir = ROOT / "data" / "raw"
    if save_parquet:
        parquet_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw; CREATE SCHEMA IF NOT EXISTS gt;")
    frames = {
        "raw.accounts": result.accounts,
        "raw.snapshots": result.snapshots,
        "raw.decisions": result.decisions,
        "raw.outcomes": result.outcomes,
        "raw.monthly_summary": result.monthly_summary,
        "gt.gt_accounts": result.gt_accounts,
        "gt.gt_potential_outcomes": result.gt_potential_outcomes,
        "gt.gt_logging_propensity": result.gt_logging_propensity,
    }
    for name, df in frames.items():
        if df is None or df.empty:
            continue
        con.register("df_tmp", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM df_tmp")
        con.unregister("df_tmp")
        if save_parquet:
            fname = parquet_dir / f"{name.replace('.', '_')}.parquet"
            df.to_parquet(fname, index=False)
    con.close()


def load_tables(db_path: Path, tables: dict[str, str]) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(str(db_path), read_only=True)
    out = {k: con.execute(q).fetchdf() for k, q in tables.items()}
    con.close()
    return out


def table_exists(db_path: Path, schema: str, name: str) -> bool:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        r = con.execute(
            "select count(*) from information_schema.tables where table_schema = ? and table_name = ?",
            [schema, name],
        ).fetchone()
        return bool(r and r[0] > 0)
    finally:
        con.close()
