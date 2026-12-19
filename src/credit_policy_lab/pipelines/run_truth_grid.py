"""Monte Carlo "truth grid": E[tau(x) | cell] for observable covariate cells.

A single simulated account-month contains one draw of idiosyncratic noise, so its
potential-outcome difference is a noisy target for CATE evaluation. We therefore estimate the
*conditional* treatment effect E[profit_a - profit_hold | cell] by pooling many independent
simulator runs (different seeds) inside observable cells, which is the standard way to build an
oracle for synthetic causal benchmarks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_policy_lab.calibration import load_calibration
from credit_policy_lab.config import ROOT, load_config
from credit_policy_lab.simulator import Simulator

SCORE_EDGES = [0, 560, 600, 640, 680, 760, 900]
SCORE_LABELS = ["<560", "560-600", "600-640", "640-680", "680-760", "760+"]
UTIL_EDGES = [-0.001, 0.1, 0.3, 0.6, 0.99]
UTIL_LABELS = ["0-0.1", "0.1-0.3", "0.3-0.6", "0.6+"]
TENURE_EDGES = [-1, 24, 10000]
TENURE_LABELS = ["<24", "24+"]
PERIODS = {2: "2-5", 3: "2-5", 4: "2-5", 5: "2-5", 6: "6-8", 7: "6-8", 8: "6-8", 9: "9-11", 10: "9-11", 11: "9-11"}


def spend_edges(train_spend_to_limit: np.ndarray) -> list[float]:
    q = np.quantile(train_spend_to_limit, [0, 0.5, 1.0])
    return [float(q[0]) - 1e-6, float(q[1]), float(q[2]) + 1e-6]


@dataclass
class CellSpec:
    spend_edges: list[float]

    def key(self, df: pd.DataFrame) -> pd.Series:
        score = pd.cut(df["bureau_score"], SCORE_EDGES, right=False, labels=SCORE_LABELS).astype(str)
        util = pd.cut(df["utilization"], UTIL_EDGES, right=True, labels=UTIL_LABELS).astype(str)
        tenure = pd.cut(df["tenure_months"], TENURE_EDGES, labels=TENURE_LABELS).astype(str)
        spend = pd.cut(df["spend_to_limit"], self.spend_edges, labels=["spend_lo", "spend_hi"]).astype(str)
        period = df["decision_month"].astype(int).map(PERIODS)
        return score + "|" + util + "|" + tenure + "|" + spend + "|" + period

    def to_dict(self) -> dict:
        return {
            "score_edges": SCORE_EDGES,
            "score_labels": SCORE_LABELS,
            "util_edges": UTIL_EDGES,
            "util_labels": UTIL_LABELS,
            "tenure_edges": TENURE_EDGES,
            "tenure_labels": TENURE_LABELS,
            "spend_edges": self.spend_edges,
            "spend_labels": ["spend_lo", "spend_hi"],
        }

    @classmethod
    def from_dict(cls, d: dict) -> CellSpec:
        return cls(spend_edges=list(d["spend_edges"]))


def build_truth_grid(cfg, n_runs: int = 12, n_accounts: int | None = None) -> tuple[pd.DataFrame, CellSpec]:
    cal = load_calibration(cfg.calibration_path)
    frames = []
    for r in range(n_runs):
        cfg_r = load_config()
        if n_accounts:
            cfg_r.raw["simulation"]["n_accounts"] = n_accounts
        sim = Simulator(cfg_r, cal, seed=cfg.seed + 1000 + r)
        res = sim.run(store_gt=True)
        po = res.gt_potential_outcomes
        snap = res.snapshots.rename(columns={"snapshot_month": "decision_month"})
        po = po.merge(
            snap[["account_id", "decision_month", "utilization", "bureau_score", "tenure_months", "spend_30d", "credit_limit"]],
            on=["account_id", "decision_month"],
            how="left",
        )
        po["spend_to_limit"] = po["spend_30d"] / po["credit_limit"].clip(lower=1)
        frames.append(po[["decision_month", "action", "utilization", "bureau_score", "tenure_months", "spend_to_limit", "profit", "spend", "el", "ead"]])
    po = pd.concat(frames, ignore_index=True)

    # spend edges from the reference training months
    from credit_policy_lab.features.warehouse import load_tables

    stl = load_tables(cfg.warehouse_path, {"p": "select spend_to_limit from analytics_marts.model_panel where split='train'"})
    spec = CellSpec(spend_edges=spend_edges(stl["p"]["spend_to_limit"].to_numpy()))
    po["cell"] = spec.key(po)

    g = (
        po.groupby(["cell", "action"], observed=True)
        .agg(n=("profit", "size"), profit=("profit", "mean"), spend=("spend", "mean"), el=("el", "mean"), ead=("ead", "mean"), cash=("profit", "mean"))
        .reset_index()
    )
    w = g.pivot_table(index="cell", columns="action", values=["profit", "spend", "el", "ead"], aggfunc="first")
    w.columns = [f"true_{v}_{a}" for v, a in w.columns]
    counts = g.groupby("cell")["n"].first()
    w["n"] = counts
    w = w.reset_index()
    for a in (1, 2):
        w[f"true_tau_profit_{a}"] = w[f"true_profit_{a}"] - w["true_profit_0"]
        w[f"true_tau_spend_{a}"] = w[f"true_spend_{a}"] - w["true_spend_0"]
        w[f"true_delta_el_{a}"] = w[f"true_el_{a}"] - w["true_el_0"]
    return w, spec


def main() -> None:
    cfg = load_config()
    grid, spec = build_truth_grid(cfg, n_runs=12)
    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.to_parquet(out_dir / "truth_grid.parquet", index=False)
    with open(out_dir / "truth_grid_spec.json", "w") as f:
        json.dump(spec.to_dict(), f, indent=2)
    print(f"truth grid: {len(grid)} cells, median n per cell {grid['n'].median():.0f} -> {out_dir / 'truth_grid.parquet'}")


if __name__ == "__main__":
    main()
