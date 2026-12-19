"""Quick sanity checks for the structural simulator (development aid).

Runs a small population, prints the portfolio summary and the mean ground-truth effect of each
action by segment x utilisation, which is the first thing to eyeball when the DGP changes.

Usage:  python scripts/sanity_sim.py [n_accounts]
"""

import sys
import time

import pandas as pd

from credit_policy_lab.calibration import load_calibration
from credit_policy_lab.config import load_config
from credit_policy_lab.simulator import Simulator


def main(n_accounts: int = 12000) -> None:
    cfg = load_config()
    cfg.raw["simulation"]["n_accounts"] = n_accounts
    sim = Simulator(cfg, load_calibration(cfg.calibration_path))
    t0 = time.time()
    res = sim.run()
    print(f"runtime {time.time() - t0:.1f}s")
    print(res.snapshots.shape, res.decisions.shape, res.outcomes.shape)
    print(res.monthly_summary.round(3).to_string())

    o = res.outcomes.merge(res.decisions, on=["decision_month", "account_id"]).merge(res.gt_accounts, on="account_id")
    print("90-day default rate", round(float(o["default_90d"].mean()), 4), "by action:",
          o.groupby("applied_action")["default_90d"].mean().round(4).tolist())
    print("cash margin by action", o.groupby("applied_action")["cash_margin"].mean().round(2).tolist())

    gt = res.gt_potential_outcomes.merge(res.gt_accounts, on="account_id")
    w = gt.pivot_table(index=["account_id", "decision_month"], columns="action",
                       values=["spend", "profit", "pd90", "ead"]).reset_index()
    w.columns = ["_".join(map(str, c)).strip("_") for c in w.columns]
    w = w.merge(res.gt_accounts, on="account_id")
    snap = res.snapshots[res.snapshots["snapshot_month"] <= 10][
        ["account_id", "snapshot_month", "utilization", "bureau_score", "tenure_months"]
    ].rename(columns={"snapshot_month": "decision_month"})
    w = w.merge(snap, on=["account_id", "decision_month"])
    w["d_spend_cli"] = w["spend_1"] - w["spend_0"]
    w["d_profit_cli"] = w["profit_1"] - w["profit_0"]
    w["d_pd_cli"] = w["pd90_1"] - w["pd90_0"]
    w["d_spend_promo"] = w["spend_2"] - w["spend_0"]
    w["d_profit_promo"] = w["profit_2"] - w["profit_0"]
    w["util_bin"] = pd.cut(w["utilization"], [-0.01, 0.3, 0.7, 0.99])
    eff = ["d_spend_cli", "d_profit_cli", "d_pd_cli", "d_spend_promo", "d_profit_promo"]
    print(w.groupby(["segment", "util_bin"], observed=True)[eff].mean().round(3).to_string())
    print(w.groupby("segment")[["spend_0", "profit_0", "pd90_0", "ead_0"]].mean().round(2))
    print("mean tenure", round(float(w["tenure_months"].mean()), 1), "score", round(float(w["bureau_score"].mean())),
          "limit", res.accounts["initial_credit_limit"].median(), "util", round(float(res.snapshots["utilization"].median()), 3))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12000)
