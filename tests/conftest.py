"""Shared pytest fixtures: a small simulated warehouse built through the real dbt project."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from credit_policy_lab.calibration import load_calibration
from credit_policy_lab.config import load_config
from credit_policy_lab.features.dbt import run_dbt
from credit_policy_lab.features.warehouse import write_raw
from credit_policy_lab.simulator import Simulator

TMP = Path("/tmp/credit_policy_lab_tests")


def _small_config(n_accounts: int = 2500, seed: int = 7):
    cfg = load_config()
    cfg.raw["simulation"]["n_accounts"] = n_accounts
    cfg.raw["seed"] = seed
    return cfg


@pytest.fixture(scope="session")
def small_warehouse() -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    db = TMP / "warehouse_test.duckdb"
    cfg = _small_config()
    sim = Simulator(cfg, load_calibration(cfg.calibration_path))
    res = sim.run(store_gt=True)
    write_raw(res, db, save_parquet=False)
    run_dbt(db)
    return db


@pytest.fixture(scope="session")
def small_config():
    return _small_config()


@pytest.fixture(scope="session")
def model_panel(small_warehouse: Path):
    con = duckdb.connect(str(small_warehouse), read_only=True)
    df = con.execute("select * from analytics_marts.model_panel").fetchdf()
    con.close()
    return df


@pytest.fixture(scope="session")
def feature_mart(small_warehouse: Path):
    con = duckdb.connect(str(small_warehouse), read_only=True)
    df = con.execute("select * from analytics_marts.feat_decision_snapshots").fetchdf()
    con.close()
    return df
