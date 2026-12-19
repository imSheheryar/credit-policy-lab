"""Programmatic dbt runner (used by pipelines, tests and CI)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from credit_policy_lab.config import ROOT

DBT_DIR = ROOT / "dbt_project"


def run_dbt(db_path: Path, select: str | None = None, full_refresh: bool = True, check: bool = True) -> str:
    env = os.environ.copy()
    env["DUCKDB_PATH"] = str(Path(db_path).resolve())
    cmd = ["dbt", "run", "--profiles-dir", ".", "--no-print"]
    if select:
        cmd += ["--select", select]
    if full_refresh:
        cmd.append("--full-refresh")
    res = subprocess.run(cmd, cwd=DBT_DIR, env=env, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"dbt run failed:\n{res.stdout[-4000:]}\n{res.stderr[-4000:]}")
    return res.stdout


def dbt_test(db_path: Path, check: bool = True) -> str:
    env = os.environ.copy()
    env["DUCKDB_PATH"] = str(Path(db_path).resolve())
    res = subprocess.run(["dbt", "test", "--profiles-dir", "."], cwd=DBT_DIR, env=env, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"dbt test failed:\n{res.stdout[-4000:]}\n{res.stderr[-4000:]}")
    return res.stdout
