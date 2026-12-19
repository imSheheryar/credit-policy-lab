"""EDA: compare the real UCI credit-card panel with the calibrated simulator."""

from __future__ import annotations

import json

import duckdb
import numpy as np

from credit_policy_lab.calibration import NTD_PER_USD, download_uci, load_uci
from credit_policy_lab.config import ROOT, load_config
from credit_policy_lab.plotting import save, style


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    cfg = load_config()
    uci = load_uci(download_uci(ROOT / cfg.raw["paths"]["uci_raw"]))
    con = duckdb.connect(str(cfg.warehouse_path), read_only=True)
    sim_snap = con.execute(
        "select * from raw.snapshots where snapshot_month between 1 and 5"
    ).fetchdf()
    sim_acc = con.execute("select * from raw.accounts").fetchdf()
    con.close()

    uci_util = (uci[[f"BILL_AMT{i}" for i in range(1, 7)]].values / uci["LIMIT_BAL"].values[:, None]).clip(-0.05, 1.3)
    uci_pay_ratio = (
        uci[[f"PAY_AMT{i}" for i in range(1, 7)]].values / np.maximum(uci[[f"BILL_AMT{i}" for i in range(1, 7)]].values, 1)
    ).clip(0, 1.5)
    pay0 = uci["PAY_0"].clip(-2, 4)
    default_by_pay0 = uci.groupby(pay0)["default"].mean()

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    ax = axes[0, 0]
    ax.hist(uci["LIMIT_BAL"] / NTD_PER_USD, bins=np.logspace(2.4, 4.6, 60), alpha=0.6, density=True, label="UCI (NT\\$30 = US\\$1)", color="#2563eb")
    ax.hist(sim_acc["initial_credit_limit"], bins=np.logspace(2.4, 4.6, 60), alpha=0.6, density=True, label="Simulator", color="#d97706")
    ax.set_xscale("log")
    ax.set_title("Initial credit limit")
    ax.set_xlabel("USD (log scale)")
    ax.legend()

    ax = axes[0, 1]
    ax.hist(uci_util.ravel()[np.isfinite(uci_util.ravel())], bins=np.linspace(-0.05, 1.2, 50), alpha=0.6, density=True, label="UCI monthly", color="#2563eb")
    ax.hist(sim_snap["utilization"], bins=np.linspace(-0.05, 1.2, 50), alpha=0.6, density=True, label="Simulator monthly", color="#d97706")
    ax.set_title("Statement utilization")
    ax.set_xlabel("bill / credit limit")
    ax.legend()

    ax = axes[1, 0]
    ax.hist(uci_pay_ratio.ravel()[np.isfinite(uci_pay_ratio.ravel())], bins=np.linspace(0, 1.5, 50), alpha=0.6, density=True, label="UCI payment / bill", color="#2563eb")
    sim_ratio = (sim_snap["payment_30d"] / (sim_snap["statement_balance"] + sim_snap["payment_30d"]).clip(lower=1)).clip(0, 1.5)
    ax.hist(sim_ratio, bins=np.linspace(0, 1.5, 50), alpha=0.6, density=True, label="Simulator", color="#d97706")
    ax.set_title("Payment ratio")
    ax.set_xlim(0, 1.1)
    ax.legend()

    ax = axes[1, 1]
    labels = {-2: "no use", -1: "full pay", 0: "current", 1: "1m late", 2: "2m late", 3: "3m late", 4: "4m+ late"}
    vals = [default_by_pay0.get(k, np.nan) for k in labels]
    ax.bar([labels[k] for k in labels], vals, color=["#9ca3af", "#9ca3af", "#9ca3af", "#f59e0b", "#dc2626", "#dc2626", "#dc2626"])
    ax.set_title("UCI default rate by months-past-due (informs PD scale)")
    ax.set_ylabel("P(default next month)")
    ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Simulator calibrated to the UCI Taiwan credit-card panel (30k cardholders, 2005)", fontsize=12, fontweight="bold")
    out = save(fig, cfg.figures_dir / "01_uci_calibration.png")

    summary = {
        "uci_default_rate": float(uci["default"].mean()),
        "uci_full_pay_share": float(
            (
                (uci[[f"PAY_AMT{i}" for i in range(1, 7)]].to_numpy() >= uci[[f"BILL_AMT{i}" for i in range(1, 7)]].to_numpy())
                & (uci[[f"BILL_AMT{i}" for i in range(1, 7)]].to_numpy() > 0)
            ).mean()
        ),
        "uci_util_median": float(np.nanmedian(uci_util)),
        "sim_util_median": float(sim_snap["utilization"].median()),
        "uci_limit_median_usd": float(np.median(uci["LIMIT_BAL"]) / NTD_PER_USD),
        "sim_limit_median_usd": float(sim_acc["initial_credit_limit"].median()),
    }
    with open(cfg.artifacts_dir / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(out, summary)


if __name__ == "__main__":
    main()
