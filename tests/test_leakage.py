"""Data-contract tests: point-in-time joins, future-data poisoning, embargo and overlap."""

from __future__ import annotations

import duckdb
import pandas as pd

from credit_policy_lab.features.dbt import run_dbt
from credit_policy_lab.features.leakage import (
    assert_no_outcome_columns,
    assert_point_in_time,
    copy_warehouse,
    flag_zero_overlap_slices,
    overlap_table,
    poison_future_data,
)

TMP = "/tmp/credit_policy_lab_tests"


def test_point_in_time_contract(feature_mart):
    assert_point_in_time(feature_mart)


def test_no_outcome_columns_in_features(feature_mart):
    assert_no_outcome_columns(feature_mart)


def test_future_data_cannot_leak(small_warehouse, feature_mart):
    """Scramble all data from month 7 onwards; features for decisions <= 6 must not change."""
    cutoff = 7
    poisoned = f"{TMP}/warehouse_poisoned.duckdb"
    copy_warehouse(small_warehouse, poisoned)
    from pathlib import Path

    poison_future_data(Path(poisoned), cutoff_month=cutoff, seed=11)
    run_dbt(Path(poisoned))
    con = duckdb.connect(poisoned, read_only=True)
    feats_poisoned = con.execute("select * from analytics_marts.feat_decision_snapshots").fetchdf()
    con.close()

    cols = sorted(set(feature_mart.columns) & set(feats_poisoned.columns))
    key = ["decision_month", "account_id"]
    a = feature_mart[feature_mart.decision_month < cutoff][cols].sort_values(key).reset_index(drop=True)
    b = feats_poisoned[feats_poisoned.decision_month < cutoff][cols].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-9)


def test_split_embargo_gap(model_panel):
    months = model_panel.groupby("split")["decision_month"].agg(["min", "max"])
    assert months.loc["train", "max"] + 3 < months.loc["test", "min"] or months.loc["train", "max"] + 3 == months.loc[
        "test", "min"
    ] - 1
    # no month belongs to two splits
    overlaps = model_panel.groupby("decision_month")["split"].nunique()
    assert (overlaps == 1).all()


def test_missing_propensity_slices_are_detected(model_panel):
    tab = overlap_table(model_panel)
    flagged = flag_zero_overlap_slices(tab, min_rate=0.005, min_n=1)
    # the historical CLI blackout (score < 600 & utilization > 0.75) must be exposed
    low_score_high_util = flagged[flagged.score_bin.astype(str).isin(["<560", "560-600"])]
    low_score_high_util = low_score_high_util[low_score_high_util.util_bin.astype(str) == "0.75+"]
    assert not low_score_high_util.empty, "expected the blackout slice to be present"
    assert (low_score_high_util["cli_rate"] == 0).any(), "blackout slice must have zero CLI exposure"
    assert low_score_high_util["cli_overlap_fail"].any(), "blackout slice should be flagged as zero overlap"
