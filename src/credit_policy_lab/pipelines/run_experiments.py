"""Experimentation lab pipeline: SRM guards, CUPED / ML-CUPED, switchback vs user-level A/B.

Outputs: ``artifacts/experiments.json`` and figures 14-16.
"""

from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from credit_policy_lab.config import load_config
from credit_policy_lab.experiments.cuped import run_cuped_lab
from credit_policy_lab.experiments.srm import run_srm_lab
from credit_policy_lab.experiments.switchback import run_switchback_lab
from credit_policy_lab.modeling.data import load_panel
from credit_policy_lab.plotting import save, style

DESIGN_LABELS = {
    "user_ab": "User-level A/B",
    "cluster_ab": "Household-cluster A/B",
    "switchback": "Switchback (naive)",
    "switchback_burnin": "Switchback + burn-in",
}
SCENARIO_LABELS = {
    "clean": "Clean",
    "sdk_drop": "SDK drop",
    "eligibility_filter": "Eligibility filter",
    "biased_hash": "Biased hash",
    "delayed_logging": "Delayed logging",
}


def fig_cuped(lab: dict, path) -> None:
    tab = pd.DataFrame(lab["table"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    colors = ["#9ca3af", "#2563eb", "#059669"]
    axes[0].bar(tab["estimator"], tab["var_reduction_pct"], color=colors)
    for i, r in tab.iterrows():
        axes[0].text(i, r.var_reduction_pct + 1, f"{r.var_reduction_pct:.0f}%", ha="center", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Variance reduction vs raw (%)")
    axes[0].set_title(f"Variance reduction (theta = {lab['theta']:.2f}, 95% CI {lab['theta_ci'][0]:.2f}-{lab['theta_ci'][1]:.2f})", loc="left")
    axes[0].tick_params(axis="x", labelsize=8)
    c = lab["curves"]
    axes[1].loglog(c["n_per_arm"], c["raw"], label="Raw", color="#9ca3af")
    axes[1].loglog(c["n_per_arm"], c["cuped"], label="CUPED", color="#2563eb")
    axes[1].loglog(c["n_per_arm"], c["ml_cuped"], label="ML-CUPED", color="#059669")
    axes[1].axhline(0.03 * lab["baseline_mean_spend"], color="#111827", ls="--", lw=0.9, label="3% of baseline spend")
    axes[1].set_xlabel("Users per arm")
    axes[1].set_ylabel("MDE (NT$), 80% power, alpha 0.05")
    axes[1].set_title("Minimum detectable effect vs sample size", loc="left")
    axes[1].legend(fontsize=8.5)
    fig.suptitle("CUPED and ML-CUPED on the real point-in-time panel (re-randomised RCT)", x=0.01, ha="left", fontweight="bold")
    save(fig, path)


def fig_srm(res: dict, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = list(res)
    shares = [res[s]["treat_share"] * 100 for s in names]
    allowed = [res[s]["metric_read_allowed"] for s in names]
    bars = axes[0].bar([SCENARIO_LABELS[s] for s in names], shares,
                       color=["#059669" if a else "#dc2626" for a in allowed])
    axes[0].axhline(50, color="#111827", ls="--", lw=0.9, label="designed 50/50")
    for b, r in zip(bars, (res[s] for s in names), strict=False):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"p={r['p_overall']:.1e}" if r["p_overall"] < 0.01 else f"p={r['p_overall']:.2f}",
                     ha="center", fontsize=7.5, rotation=0)
    axes[0].set_ylabel("Observed treated share (%)")
    axes[0].set_title("Observed assignment vs designed 50/50\n(red = metric read blocked)", loc="left")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].legend(fontsize=8)
    dims = [f"{r.dimension}:{r.level}" for r in res["biased_hash"]["per_dimension"].itertuples()]
    mat = []
    for s in names:
        pv = {f"{r.dimension}:{r.level}": r.p_value for r in res[s]["per_dimension"].itertuples()}
        mat.append([-np.log10(max(pv.get(k, 1.0), 1e-12)) for k in dims])
    mat = np.array(mat)
    im = axes[1].imshow(mat, cmap="Reds", aspect="auto", vmin=0)
    axes[1].set_xticks(range(len(dims)))
    axes[1].set_xticklabels(dims, rotation=60, fontsize=7)
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels([SCENARIO_LABELS[s] for s in names], fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axes[1].text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.5)
    axes[1].axvline(len(dims) - 1e-9, color="white")
    fig.colorbar(im, ax=axes[1], label="-log10 p (per segment, Bonferroni)")
    axes[1].set_title("Per-dimension SRM: the biased hash cancels in aggregate\nbut is caught on 'device:android'", loc="left")
    axes[1].grid(False)
    save(fig, path)


def fig_switchback(lab: dict, path) -> None:
    reps = lab["reps"]
    summ = lab["summary"].set_index("design")
    designs = list(DESIGN_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    data = [100 * reps.loc[reps.design == d, "estimate"] for d in designs]
    axes[0].boxplot(data, tick_labels=[DESIGN_LABELS[d] for d in designs], showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor="#dbeafe"))
    axes[0].axhline(100 * lab["truth"], color="#dc2626", ls="--", lw=1.2, label=f"True rollout effect ({100 * lab['truth']:.2f}%)")
    axes[0].set_ylabel("Estimated CLI effect on spend (%)")
    axes[0].set_title("Monte Carlo estimates vs true policy value", loc="left")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].legend(fontsize=8.5)
    bias = [100 * summ.loc[d, "bias_pct_of_truth"] for d in designs]
    cov = [100 * summ.loc[d, "coverage"] for d in designs]
    x = np.arange(len(designs))
    axes[1].bar(x - 0.2, bias, 0.4, color="#dc2626", alpha=0.85, label="Bias (% of true effect)")
    axes[1].bar(x + 0.2, cov, 0.4, color="#059669", alpha=0.85, label="95% CI coverage (%)")
    axes[1].axhline(95, color="#111827", ls=":", lw=0.9)
    axes[1].axhline(0, color="#9ca3af", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DESIGN_LABELS[d] for d in designs], fontsize=8)
    axes[1].set_title("Bias and CI coverage", loc="left")
    axes[1].legend(fontsize=8.5)
    fig.suptitle(f"Switchback vs user-level A/B: capacity {100 * 0.35:.0f}%, household spillover, carryover decay",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, path)


def main(config_path: str | None = None) -> None:
    style()
    t0 = time.time()
    cfg = load_config(config_path)
    figs = cfg.figures_dir
    exp = cfg.experiments

    panel = load_panel(cfg.warehouse_path)
    train = panel[panel.split == "train"]
    cuped = run_cuped_lab(train, cfg.seed, n_boot=exp["bootstrap_reps"])
    fig_cuped(cuped, figs / "14_cuped.png")
    print(f"[{time.time() - t0:6.1f}s] CUPED done")
    for r in cuped["table"]:
        print("  ", r["estimator"], f"var -{r['var_reduction_pct']:.1f}%", f"MDE@100k {r['mde_at_100k_per_arm']:.0f}",
              f"n/arm for 3%: {r['n_per_arm_for_3pct_lift']:,}")

    srm = run_srm_lab(exp["srm_n_users"], cfg.seed + 1, exp["srm_alpha"])
    fig_srm(srm, figs / "15_srm.png")
    print(f"[{time.time() - t0:6.1f}s] SRM lab done")
    for k, v in srm.items():
        print(f"   {k:20s} share={v['treat_share']:.3f} p={v['p_overall']:.2e} dim_flag={v['srm_any_dimension']} read={v['metric_read_allowed']}")

    sb_cfg = exp["switchback"]
    sw = run_switchback_lab({"capacity_share": sb_cfg["capacity_share"], "carryover_decay": sb_cfg["carryover_decay"],
                             "spillover_share": sb_cfg["spillover_share"]}, sb_cfg["n_reps"], sb_cfg["cohort_size"], cfg.seed + 2)
    fig_switchback(sw, figs / "16_switchback.png")
    print(f"[{time.time() - t0:6.1f}s] switchback lab done")
    print(sw["summary"].round(3).to_string(index=False))

    out = {
        "runtime_sec": time.time() - t0,
        "cuped": {k: v for k, v in cuped.items() if k != "curves"},
        "srm": {k: {kk: vv for kk, vv in v.items() if kk != "per_dimension"} for k, v in srm.items()},
        "srm_per_dimension": {k: v["per_dimension"].to_dict(orient="records") for k, v in srm.items()},
        "switchback": {"truth": sw["truth"], "summary": sw["summary"].to_dict(orient="records")},
    }
    with open(cfg.artifacts_dir / "experiments.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"[{time.time() - t0:6.1f}s] saved artifacts/experiments.json")


if __name__ == "__main__":
    main()
