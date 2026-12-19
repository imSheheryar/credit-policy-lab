"""Generate the semi-synthetic portfolio and load it into the DuckDB warehouse."""

from __future__ import annotations

import json
import time

from credit_policy_lab.calibration import load_calibration
from credit_policy_lab.config import load_config
from credit_policy_lab.features.warehouse import write_raw
from credit_policy_lab.simulator import Simulator


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    t0 = time.time()
    sim = Simulator(cfg, load_calibration(cfg.calibration_path))
    res = sim.run(store_gt=True)
    write_raw(res, cfg.warehouse_path)
    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "n_accounts": int(len(res.accounts)),
        "n_decision_rows": int(len(res.outcomes)),
        "decision_months": cfg.sim["decision_months"],
        "splits": cfg.sim["split_months"],
        "drift_month": cfg.sim["drift_month"],
        "monthly_summary": res.monthly_summary.round(4).to_dict(orient="records"),
        "overall": {
            "default_90d_rate": float(res.outcomes["default_90d"].mean()),
            "mean_cash_margin": float(res.outcomes["cash_margin"].mean()),
        },
    }
    with open(cfg.artifacts_dir / "sim_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"simulated {summary['n_accounts']:,} accounts, {summary['n_decision_rows']:,} decision rows "
        f"in {summary['runtime_sec']}s -> {cfg.warehouse_path}"
    )


if __name__ == "__main__":
    main()
