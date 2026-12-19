"""Training/serving skew guard: the runtime FeatureBuilder must reproduce the dbt feature store."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from credit_policy_lab.features.runtime import FeatureBuilder
from credit_policy_lab.modeling.data import FEATURES, MODEL_FEATURES


def test_runtime_features_match_dbt(small_warehouse, feature_mart):
    con = duckdb.connect(str(small_warehouse), read_only=True)
    snap = con.execute("select * from raw.snapshots").fetchdf()
    accounts = con.execute("select * from raw.accounts").fetchdf()
    con.close()

    fb = FeatureBuilder(accounts)
    frames = []
    for s in sorted(snap["snapshot_month"].unique()):
        f = fb.update(snap[snap["snapshot_month"] == s])
        if s + 1 >= 2:
            frames.append(f)
    runtime = pd.concat(frames, ignore_index=True)

    dbt = feature_mart[["account_id", *FEATURES]].copy()
    dbt["decision_month"] = dbt["decision_month"].astype(int)
    runtime["decision_month"] = runtime["decision_month"].astype(int)
    merged = dbt.merge(runtime, on=["account_id", "decision_month"], suffixes=("_dbt", "_rt"), how="inner")
    assert len(merged) == len(dbt), "runtime builder must cover every dbt decision row"
    # decision_month is the join key itself (exact match guaranteed by the merge)
    for c in MODEL_FEATURES:
        a = merged[f"{c}_dbt"].to_numpy(dtype=float)
        b = merged[f"{c}_rt"].to_numpy(dtype=float)
        both_nan = np.isnan(a) & np.isnan(b)
        diff = np.abs(np.nan_to_num(a, nan=1e9) - np.nan_to_num(b, nan=1e9))
        assert (both_nan | (diff < 1e-6)).all(), f"feature {c} mismatch (max diff {np.nanmax(diff):.6g})"
