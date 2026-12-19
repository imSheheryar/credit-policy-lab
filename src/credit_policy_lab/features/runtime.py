"""Runtime (low-latency) feature builder for decision-time scoring.

The SQL feature store (dbt) is the source of truth for training; this module recomputes the
same point-in-time features incrementally from the snapshot stream so that policies can be
scored online (and inside counterfactual simulator runs). ``tests/test_feature_parity.py``
asserts that both implementations produce identical values on the logged history
(training/serving skew guard).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_policy_lab.modeling.data import FEATURES

HIST_COLS = [
    "snapshot_month",
    "account_id",
    "credit_limit",
    "statement_balance",
    "utilization",
    "spend_30d",
    "payment_30d",
    "dpd_months",
    "promo_active",
    "promo_months_remaining",
    "bureau_score",
    "tenure_months",
]


class FeatureBuilder:
    def __init__(self, accounts: pd.DataFrame):
        acc = accounts.copy()
        acc["household_member"] = (acc["household_id"] >= 0).astype(int)
        self.acc = acc[["account_id", "age", "tenure_months_at_open", "region", "device", "household_member"]]
        self.hist = pd.DataFrame(columns=HIST_COLS)
        self._prev_limit: dict[int, float] = {}
        self._last_limit: dict[int, float] = {}
        # Persistent CLI event log: (account_id, snapshot_month in which the increase is observed).
        # dbt derives the same events with lag(credit_limit) over the full history and counts
        # them in the window [d - 12, d - 1]; we must accumulate across updates to match.
        self._cli_events: list[tuple[int, int]] = []

    def update(self, snap: pd.DataFrame) -> pd.DataFrame:
        snap = snap.copy()
        d = int(snap["snapshot_month"].iloc[0]) + 1
        # track CLI events (limit increases between consecutive snapshots)
        for acc_id, lim in zip(snap["account_id"].to_numpy(), snap["credit_limit"].to_numpy(), strict=False):
            prev = self._last_limit.get(int(acc_id))
            if prev is not None and lim > prev:
                self._cli_events.append((int(acc_id), d - 1))
            self._last_limit[int(acc_id)] = float(lim)
        self.hist = pd.concat([self.hist, snap[HIST_COLS]], ignore_index=True)

        hist = self.hist
        h3 = hist[hist["snapshot_month"] >= d - 3]
        h3g = h3.assign(pr=h3["payment_30d"] / (h3["statement_balance"] + h3["payment_30d"]).replace(0, np.nan)).groupby("account_id").agg(
            spend_3m_avg=("spend_30d", "mean"), util_3m_avg=("utilization", "mean"), pay_ratio_3m=("pr", "mean")
        )
        h6 = hist[hist["snapshot_month"] >= d - 6]
        # vectorised aggregates (a per-group Python lambda is ~50x slower on 40k accounts)
        h6 = h6.assign(dpd_pos=(h6["dpd_months"].to_numpy() >= 1).astype(float))
        h6g = h6.groupby("account_id").agg(
            max_dpd_6m=("dpd_months", "max"),
            dpd_count_6m=("dpd_pos", "sum"),
            promo_months_6m=("promo_active", "sum"),
        )
        score3 = hist.loc[hist["snapshot_month"] == d - 3, ["account_id", "bureau_score"]].rename(columns={"bureau_score": "score_3m_ago"})
        util6 = hist.loc[hist["snapshot_month"] == d - 6, ["account_id", "utilization"]].rename(columns={"utilization": "util_6m_ago"})
        cli = pd.DataFrame(self._cli_events, columns=["account_id", "snapshot_month"])
        if len(cli):
            cli = cli[cli["snapshot_month"] >= d - 12]
            cli = cli.groupby("account_id").size().rename("cli_count_12m").reset_index()

        f = (
            snap[["account_id", "credit_limit", "statement_balance", "utilization", "spend_30d", "payment_30d", "dpd_months",
                  "promo_active", "promo_months_remaining", "bureau_score", "tenure_months"]]
            .merge(self.acc, on="account_id", how="left")
            .merge(h3g.reset_index(), on="account_id", how="left")
            .merge(h6g.reset_index(), on="account_id", how="left")
            .merge(score3, on="account_id", how="left")
            .merge(util6, on="account_id", how="left")
        )
        f = f.merge(cli, on="account_id", how="left") if len(cli) else f.assign(cli_count_12m=0.0)
        f["cli_count_12m"] = f["cli_count_12m"].fillna(0.0)
        f["decision_month"] = float(d)
        f["log_credit_limit"] = np.log(f["credit_limit"].clip(lower=1))
        f["balance_to_limit"] = f["statement_balance"] / f["credit_limit"].clip(lower=1)
        f["spend_to_limit"] = f["spend_30d"] / f["credit_limit"].clip(lower=1)
        f["headroom"] = 1.0 - f["utilization"]
        f["spend_trend"] = f["spend_30d"] / f["spend_3m_avg"].replace(0, np.nan) - 1.0
        f["score_change_3m"] = f["bureau_score"] - f["score_3m_ago"].fillna(f["bureau_score"])
        f["util_trend_6m"] = f["utilization"] - f["util_6m_ago"].fillna(f["utilization"])
        out = f[["account_id", *FEATURES]].copy()
        for c in FEATURES:
            out[c] = out[c].astype(float)
        return out.reset_index(drop=True)
