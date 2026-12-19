"""Causal pipeline: nuisances, calibration, CATE estimators, refutations, truth-grid evaluation.

Outputs (in ``artifacts/``):
* ``cate_train.parquet`` / ``cate_test.parquet`` - CATE scores, CIs, propensities, nuisances
* ``causal_metrics.json`` - calibration, ATE, CATE recovery, refutation, forest coverage
* figures 02-08 in ``reports/figures``
* ``models/`` joblib bundles
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_policy_lab.config import ROOT, load_config
from credit_policy_lab.evaluation import attach_truth, cell_metrics
from credit_policy_lab.modeling.calibration import reliability_curve
from credit_policy_lab.modeling.cate import (
    aipw_ate,
    build_psi_matrix,
    dr_learner,
    fit_causal_forest,
    fit_linear_dml,
    forest_point_ci,
)
from credit_policy_lab.modeling.data import FEATURES, MODEL_FEATURES, add_risk_adjusted_profit, load_panel
from credit_policy_lab.modeling.nuisance import fit_outcome_models, fit_pd, fit_propensity
from credit_policy_lab.modeling.refutation import (
    e_value,
    e_value_from_standardized,
    placebo_treatment,
    refit_aipw,
    subset_refutation,
)
from credit_policy_lab.pipelines.run_truth_grid import CellSpec
from credit_policy_lab.plotting import SEGMENT_COLORS, save, style
from credit_policy_lab.simulator.constants import A_CLI, A_HOLD, A_PROMO, SEGMENT_NAMES

N_SUB = 80_000


def load_truth_grid(artifacts: Path) -> tuple[pd.DataFrame, CellSpec]:
    grid = pd.read_parquet(artifacts / "truth_grid.parquet")
    with open(artifacts / "truth_grid_spec.json") as f:
        spec = CellSpec.from_dict(json.load(f))
    return grid, spec


def attach_cell_truth(df: pd.DataFrame, grid: pd.DataFrame, spec: CellSpec) -> pd.DataFrame:
    df = df.copy()
    df["cell"] = spec.key(df)
    cols = ["cell", "n", "true_profit_0", "true_profit_1", "true_profit_2", "true_tau_profit_1", "true_tau_profit_2",
            "true_tau_spend_1", "true_tau_spend_2", "true_el_0", "true_el_1", "true_el_2"]
    g = grid[cols].rename(columns={c: c.replace("true_", "cell_") for c in cols if c != "cell"})
    return df.merge(g, on="cell", how="left")


def fit_stage(cfg) -> dict:
    t0 = time.time()
    seed = cfg.seed
    m = cfg.modeling
    panel = load_panel(cfg.warehouse_path)
    tr = panel[panel.split == "train"].reset_index(drop=True)
    te = panel[panel.split == "test"].reset_index(drop=True)
    X_tr, X_te = tr[MODEL_FEATURES].to_numpy(), te[MODEL_FEATURES].to_numpy()
    a_tr, a_te = tr["applied_action"].to_numpy(int), te["applied_action"].to_numpy(int)
    print(f"[{time.time()-t0:6.1f}s] panel loaded: train {len(tr):,} / test {len(te):,}")

    pd_oof, pd_te, pd_metrics, pd_raw_oof, pd_raw_te, pd_iso, pd_model = fit_pd(
        X_tr, tr["default_90d"].to_numpy(), X_te, te["default_90d"].to_numpy(), m, seed
    )
    tr = add_risk_adjusted_profit(tr, pd_oof, cfg.sim["lgd"])
    te = add_risk_adjusted_profit(te, pd_te, cfg.sim["lgd"])
    print(f"[{time.time()-t0:6.1f}s] PD model fitted")

    e_tr, e_te, e_metrics, ctx_prop = fit_propensity(a_tr, X_tr, a_te, X_te, m, seed)
    print(f"[{time.time()-t0:6.1f}s] propensity fitted")

    targets_tr = {
        "profit": tr["profit_riskadj"].to_numpy(),
        "spend": tr["spend_next_30d"].to_numpy(),
        "default": tr["default_90d"].to_numpy(float),
    }
    targets_te = {
        "profit": te["profit_riskadj"].to_numpy(),
        "spend": te["spend_next_30d"].to_numpy(),
        "default": te["default_90d"].to_numpy(float),
    }
    mu_tr, mu_te, mu_models = fit_outcome_models(X_tr, a_tr, X_te, a_te, targets_tr, targets_te, m, seed)
    print(f"[{time.time()-t0:6.1f}s] outcome models fitted")

    psi_tr = {k: build_psi_matrix(targets_tr[k], a_tr, mu_tr[k], e_tr) for k in ("profit", "spend", "default")}
    dr_te = {k: dr_learner(X_tr, psi_tr[k], X_te, seed=seed) for k in ("profit", "spend", "default")}
    print(f"[{time.time()-t0:6.1f}s] DR-Learners fitted")

    # DML (LinearDML) ATE on spend, CLI vs hold and promo vs hold
    dml = {}
    for a_t in (A_CLI, A_PROMO):
        mask = (a_tr == a_t) | (a_tr == A_HOLD)
        est = fit_linear_dml(X_tr[mask], (a_tr[mask] == a_t).astype(int), targets_tr["spend"][mask], seed)
        point = float(est.ate(X_te, T0=0, T1=1))
        lo, hi = est.ate_interval(X_te, alpha=0.05, T0=0, T1=1)
        dml[int(a_t)] = {"ate": float(point), "ci": [float(lo), float(hi)]}
    print(f"[{time.time()-t0:6.1f}s] LinearDML fitted: {dml}")

    # Causal forests
    rng = np.random.default_rng(seed + 5)
    cf_cfg = m["causal_forest"]
    cf_specs = {
        "cli_spend": (A_CLI, "spend"),
        "cli_profit": (A_CLI, "profit"),
        "promo_profit": (A_PROMO, "profit"),
    }
    forests, cf_test = {}, {}
    for name, (a_t, tgt) in cf_specs.items():
        idx = np.flatnonzero((a_tr == a_t) | (a_tr == A_HOLD))
        if len(idx) > N_SUB:
            idx = rng.choice(idx, N_SUB, replace=False)
        y = targets_tr[tgt][idx]
        if tgt == "profit":
            y = tr["profit_riskadj"].to_numpy()[idx]
        cf = fit_causal_forest(
            X_tr[idx], (a_tr[idx] == a_t).astype(int), y, seed=seed,
            n_estimators=cf_cfg["n_estimators"], min_samples_leaf=cf_cfg["min_samples_leaf"],
            max_depth=cf_cfg["max_depth"], subsample=cf_cfg["subsample_fraction"],
        )
        tau, lo, hi = forest_point_ci(cf, X_te, alpha=0.05)
        forests[name] = cf
        cf_test[name] = {"tau": tau, "lo": lo, "hi": hi}
        print(f"[{time.time()-t0:6.1f}s] causal forest {name} fitted")

    return dict(
        cfg=cfg, propensity_model=ctx_prop, tr=tr, te=te, X_tr=X_tr, X_te=X_te, a_tr=a_tr, a_te=a_te,
        pd_metrics=pd_metrics, pd_raw_oof=pd_raw_oof, pd_raw_te=pd_raw_te, pd_iso=pd_iso, pd_model=pd_model,
        e_tr=e_tr, e_te=e_te, e_metrics=e_metrics, mu_tr=mu_tr, mu_te=mu_te, mu_models=mu_models,
        psi_tr=psi_tr, dr_te=dr_te, dml=dml, forests=forests, cf_test=cf_test, targets_tr=targets_tr, runtime=time.time() - t0,
    )


def evaluate_truth(ctx: dict) -> dict:
    cfg = ctx["cfg"]
    te, _X_tr = ctx["te"], ctx["X_tr"]
    te_t = attach_truth(te, cfg.warehouse_path)
    grid, spec = load_truth_grid(cfg.artifacts_dir)
    te_t = attach_cell_truth(te_t, grid, spec)
    mask = te_t["cell_tau_profit_1"].notna().to_numpy()
    print(f"cell truth coverage: {mask.mean():.3f}")

    overlap_true = ((te_t["true_e_cli"] >= 0.02) & (te_t["true_e_promo"] >= 0.02)).to_numpy()
    res: dict = {"cell_truth_coverage": float(mask.mean()), "true_overlap_share": float(overlap_true.mean())}
    w = te_t["n"].fillna(0.0).to_numpy()  # cells without Monte-Carlo truth carry zero weight

    # cell-level heterogeneity recovery
    cell_tables = {}
    for target, key in (("profit", "profit"), ("spend", "spend")):
        for a in (A_CLI, A_PROMO):
            true_cell = np.stack([np.zeros(len(te_t)), te_t["cell_tau_profit_1"].to_numpy() if target == "profit" else te_t["cell_tau_spend_1"].to_numpy(),
                                  te_t["cell_tau_profit_2"].to_numpy() if target == "profit" else te_t["cell_tau_spend_2"].to_numpy()], 1)
            met, tab = cell_metrics(ctx["dr_te"][key].cate[mask], true_cell[mask], w[mask], a)
            res[f"dr_{key}_a{a}"] = met
            cell_tables[f"dr_{key}_a{a}"] = tab
    # causal forest cell metrics
    for name in ("cli_spend", "cli_profit", "promo_profit"):
        a = A_CLI if name.startswith("cli") else A_PROMO
        key = "spend" if name.endswith("spend") else "profit"
        tau = ctx["cf_test"][name]
        pred = np.zeros((len(te_t), 3))
        pred[:, a] = tau["tau"]
        true_cell = np.zeros((len(te_t), 3))
        true_cell[:, a] = te_t[f"cell_tau_{key}_{a}"].to_numpy()
        met, tab = cell_metrics(pred[mask], true_cell[mask], w[mask], a)
        lo = np.zeros((len(te_t), 3))
        hi = np.zeros((len(te_t), 3))
        lo[:, a], hi[:, a] = tau["lo"], tau["hi"]
        tc = true_cell[:, a]
        res[f"cf_{name}"] = met | {
            "ci95_coverage_vs_cell_truth": float(((tc >= lo[:, a]) & (tc <= hi[:, a]))[mask].mean()),
            "mean_ci_width": float((hi[:, a] - lo[:, a]).mean()),
        }
        cell_tables[f"cf_{name}"] = tab

    # row-level bias by overlap region (noisy target, but population bias is informative)
    for key in ("profit", "spend"):
        col_t = [te_t[f"true_tau_{key}_1"], te_t[f"true_tau_{key}_2"]]
        pred = ctx["dr_te"][key].cate
        res[f"row_bias_{key}_in_overlap"] = {
            "cli": float((pred[overlap_true, 1] - col_t[0].to_numpy()[overlap_true]).mean()),
            "promo": float((pred[overlap_true, 2] - col_t[1].to_numpy()[overlap_true]).mean()),
        }
        res[f"row_bias_{key}_out_overlap"] = {
            "cli": float((pred[~overlap_true, 1] - col_t[0].to_numpy()[~overlap_true]).mean()),
            "promo": float((pred[~overlap_true, 2] - col_t[1].to_numpy()[~overlap_true]).mean()),
        }

    # CI coverage of DR-Learner vs cell truth
    for a in (A_CLI, A_PROMO):
        lo, hi = ctx["dr_te"]["profit"].cate_lo[:, a], ctx["dr_te"]["profit"].cate_hi[:, a]
        tc = te_t[f"cell_tau_profit_{a}"].to_numpy()
        res[f"dr_profit_a{a}_ci95_coverage_vs_cell_truth"] = float(((tc >= lo) & (tc <= hi))[mask].mean())

    # naive (unadjusted) contrast vs true effect
    y = te["profit_riskadj"].to_numpy()
    a = ctx["a_te"]
    naive = {int(a_t): float(y[a == a_t].mean() - y[a == A_HOLD].mean()) for a_t in (A_CLI, A_PROMO)}
    true_ate_cell = {int(a_t): float(np.average(te_t[f"cell_tau_profit_{a_t}"].to_numpy()[mask], weights=w[mask]))
                     for a_t in (A_CLI, A_PROMO)}
    res["naive_contrast_profit"] = naive
    res["true_cell_ate_profit"] = true_ate_cell
    for a_t in (A_CLI, A_PROMO):
        ate, se = aipw_ate(ctx["targets_tr"]["profit"], ctx["a_tr"], ctx["mu_tr"]["profit"], ctx["e_tr"], a_t)
        res[f"aipw_ate_profit_a{a_t}"] = {"ate": ate, "se": se, "ci": [ate - 1.96 * se, ate + 1.96 * se]}
    return res, te_t, cell_tables


def run_refutations(ctx: dict) -> dict:
    cfg = ctx["cfg"]
    X, y, a = ctx["X_tr"], ctx["targets_tr"]["profit"], ctx["a_tr"]
    rng = np.random.default_rng(cfg.seed + 9)
    sub = 50_000
    idx = rng.choice(len(y), sub, replace=False)
    a_bin = (a == A_CLI).astype(int)
    real_ate, _ = aipw_ate(y, a, ctx["mu_tr"]["profit"], ctx["e_tr"], A_CLI)
    placebo = placebo_treatment(X[idx], y[idx], a_bin[idx], n_perm=20, seed=cfg.seed, rng=rng)
    neg_y = ctx["tr"]["spend_30d"].to_numpy()  # pre-decision spend: cannot respond to the action
    neg_ate, neg_se = refit_aipw(X[idx], neg_y[idx], a_bin[idx], seed=cfg.seed + 77)
    subsets = subset_refutation(X, y, a_bin, n_subsets=10, share=0.6, seed=cfg.seed, rng=rng)
    sd_y = float(y.std())
    default_ate, _ = aipw_ate(ctx["targets_tr"]["default"], a, ctx["mu_tr"]["default"], ctx["e_tr"], A_CLI)
    rr_default = float(ctx["mu_tr"]["default"][:, A_CLI].mean() / ctx["mu_tr"]["default"][:, A_HOLD].mean())
    out = {
        "real_ate_profit_cli": real_ate,
        "placebo_ate_mean": float(np.mean(placebo)),
        "placebo_ate_p05": float(np.quantile(placebo, 0.05)),
        "placebo_ate_p95": float(np.quantile(placebo, 0.95)),
        "placebo_ates": placebo,
        "negative_control_ate": neg_ate,
        "negative_control_ci": [neg_ate - 1.96 * neg_se, neg_ate + 1.96 * neg_se],
        "subset_ates": subsets,
        "subset_ate_mean": float(np.mean(subsets)),
        "e_value_profit": e_value_from_standardized(real_ate, sd_y),
        "e_value_default": e_value(rr_default),
        "default_ate_cli": default_ate,
        "default_risk_ratio_cli_vs_hold": rr_default,
    }
    return out


# --------------------------------------------------------------------------------------- figures
def make_figures(ctx, truth, refutation, te_t, cell_tables) -> None:
    import matplotlib.pyplot as plt

    style()
    figs = ctx["cfg"].figures_dir
    dr_p, dr_s, _dr_d = ctx["dr_te"]["profit"], ctx["dr_te"]["spend"], ctx["dr_te"]["default"]

    # 02 overlap / positivity
    from credit_policy_lab.features.leakage import overlap_table

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for a, label, color in ((1, "CLI propensity", "#2563eb"), (2, "Promo propensity", "#d97706")):
        ax.hist(np.clip(ctx["e_te"][:, a], 1e-4, 1), bins=np.logspace(-4, 0, 50), alpha=0.6, label=label, color=color)
    ax.axvline(0.02, color="red", ls="--", lw=1, label="overlap floor (0.02)")
    ax.set_xscale("log")
    ax.set_xlabel("estimated propensity ê_a(x) (log)")
    ax.set_ylabel("accounts")
    ax.set_title("Propensity mass concentrates near zero")
    ax.legend()

    ax = axes[1]
    tab = overlap_table(ctx["te"])
    piv = tab.pivot(index="score_bin", columns="util_bin", values="cli_rate").fillna(0)
    im = ax.imshow(piv.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=0.5)
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_title("Raw CLI treatment rate\nscore × utilization (blackout = 0)")
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[2]
    bins = np.linspace(0, 0.4, 21)
    idx = np.digitize(ctx["e_te"][:, 1], bins[1:-1])
    mean_e = [ctx["e_te"][idx == b, 1].mean() for b in range(20) if (idx == b).sum() > 50]
    mean_t = [te_t["true_e_cli"].to_numpy()[idx == b].mean() for b in range(20) if (idx == b).sum() > 50]
    ax.scatter(mean_t, mean_e, s=20, color="#2563eb")
    lim = max(max(mean_t), max(mean_e)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("true marginal propensity e_cli(x)")
    ax.set_ylabel("estimated ê_cli(x)")
    ax.set_title("Estimated vs true propensity (binned)")
    fig.suptitle("Positivity trap: historical blackouts create zero-overlap regions", fontweight="bold")
    save(fig, figs / "02_propensity_overlap.png")

    # 03 calibration
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    y_te = ctx["te"]["default_90d"].to_numpy()
    rc_raw = reliability_curve(y_te, ctx["pd_raw_te"], 15)
    rc_cal = reliability_curve(y_te, ctx["te"]["pd_hat"].to_numpy(), 15)
    ax = axes[0]
    ax.plot(rc_raw.mean_pred, rc_raw.frac_pos, "o-", color="#9ca3af", label="LightGBM raw")
    ax.plot(rc_cal.mean_pred, rc_cal.frac_pos, "o-", color="#2563eb", label="isotonic (calibrated)")
    m = ctx["pd_metrics"]
    ax.plot([0, 0.15], [0, 0.15], "k--", lw=0.8)
    ax.set_xlabel("predicted PD90")
    ax.set_ylabel("observed default rate")
    ax.set_title(f"PD calibration (test)\nECE {m['raw_test']['ece']:.4f} → {m['calibrated_test']['ece']:.4f}, Gini {m['calibrated_test']['gini']:.3f}")
    ax.legend()
    ax = axes[1]
    ece_by_action = ctx["e_metrics"]["ece_by_action"]
    ece = [ece_by_action[a if a in ece_by_action else str(a)]["ece"] for a in range(3)]
    ax.bar(["hold", "CLI", "promo"], ece, color=["#6b7280", "#2563eb", "#d97706"])
    for i, v in enumerate(ece):
        ax.text(i, v + 0.0005, f"{v:.4f}", ha="center")
    ax.set_title("Propensity ECE by action (cross-fitted)")
    ax.set_ylabel("ECE")
    ax = axes[2]
    p = ctx["te"]["pd_hat"].to_numpy()
    ax.hist(p[y_te == 0], bins=60, alpha=0.6, density=True, label="non-default", color="#9ca3af")
    ax.hist(p[y_te == 1], bins=60, alpha=0.6, density=True, label="default 90d", color="#dc2626")
    ax.set_xlabel("calibrated PD90")
    ax.set_title(f"PD separation (KS {m['calibrated_test']['ks']:.3f})")
    ax.legend()
    fig.suptitle("Nuisance model diagnostics", fontweight="bold")
    save(fig, figs / "03_calibration.png")

    # 04 CATE recovery at cell level
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
    specs = [
        ("dr_profit_a1", "CLI vs hold: incremental profit ($/account/month)", "#2563eb"),
        ("dr_profit_a2", "Promo vs hold: incremental profit ($/account/month)", "#d97706"),
        ("dr_spend_a1", "CLI vs hold: incremental spend ($/account/month)", "#059669"),
        ("dr_spend_a2", "Promo vs hold: incremental spend ($/account/month)", "#7c3aed"),
    ]
    for ax, (k, title, color) in zip(axes.ravel(), specs, strict=False):
        tab = cell_tables[k]
        met = truth[k]
        ax.scatter(tab.true_cate, tab.pred_cate, s=np.clip(tab.n / 15, 10, 400), alpha=0.6, color=color, edgecolor="k", lw=0.3)
        lo = min(tab.true_cate.min(), tab.pred_cate.min())
        hi = max(tab.true_cate.max(), tab.pred_cate.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("true cell CATE (Monte Carlo)")
        ax.set_ylabel("predicted cell CATE (DR-Learner)")
        ax.set_title(f"{title}\nSpearman ρ {met['weighted_spearman']:.2f} · wPEHE ${met['weighted_pehe']:.2f}", fontsize=10)
    fig.suptitle("Heterogeneity recovery by effect decile of the predicted CATE (bubble = cell size)", fontweight="bold")
    save(fig, figs / "04_cate_recovery.png")

    # 05 CATE by segment
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=False)
    pred = dr_p.cate
    for ax, a, label in ((axes[0], A_CLI, "CLI"), (axes[1], A_PROMO, "Promo")):
        segs = list(SEGMENT_NAMES)
        true_v = [te_t.loc[te_t.segment == s, f"cell_tau_profit_{a}"].mean() for s in segs]
        pred_v = [pred[(te_t.segment == s).to_numpy(), a].mean() for s in segs]
        x = np.arange(len(segs))
        ax.bar(x - 0.2, true_v, 0.4, color=[SEGMENT_COLORS[s] for s in segs], alpha=0.9, label="true (Monte Carlo)")
        ax.bar(x + 0.2, pred_v, 0.4, color=[SEGMENT_COLORS[s] for s in segs], alpha=0.4, hatch="//", label="predicted (DR-Learner)")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [s.replace("_", " ") for s in segs], rotation=15)
        ax.set_title(f"{label} effect on risk-adjusted profit by latent segment")
        ax.set_ylabel("Δ profit ($/account/month)")
        ax.legend()
    save(fig, figs / "05_cate_by_segment.png")

    # 06 CATE distributions
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    ax.hist(np.clip(dr_s.cate[:, 1], -50, 600), bins=80, alpha=0.6, label="DR-Learner", color="#059669", density=True)
    ax.hist(np.clip(ctx["cf_test"]["cli_spend"]["tau"], -50, 600), bins=80, alpha=0.6, label="Causal forest", color="#9ca3af", density=True)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("CATE CLI → spend ($/account/month)")
    ax.set_title("Spend uplift distribution: DR-Learner vs causal forest")
    ax.legend()
    ax = axes[1]
    data = [np.clip(dr_p.cate[(te_t.segment == s).to_numpy(), 1], -200, 60) for s in SEGMENT_NAMES]
    vp = ax.violinplot(data, showmedians=True, widths=0.8)
    for body, s in zip(vp["bodies"], SEGMENT_NAMES, strict=False):
        body.set_facecolor(SEGMENT_COLORS[s])
        body.set_alpha(0.6)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(1, len(SEGMENT_NAMES) + 1), [s.replace("_", " ") for s in SEGMENT_NAMES], rotation=15)
    ax.set_title("CLI profit CATE by latent segment (DR-Learner)")
    ax.set_ylabel("Δ profit ($/account/month)")
    save(fig, figs / "06_cate_distribution.png")

    # 07 SHAP
    try:
        import shap

        rng = np.random.default_rng(ctx["cfg"].seed)
        Xs = ctx["X_te"][rng.choice(len(ctx["X_te"]), 3000, replace=False)]
        expl = shap.TreeExplainer(ctx["pd_model"])
        sv = expl.shap_values(Xs)
        fig = plt.figure(figsize=(9, 6))
        shap.summary_plot(sv, Xs, feature_names=MODEL_FEATURES, show=False, max_display=14)
        fig.suptitle("SHAP: drivers of 90-day default (LightGBM PD model)", fontweight="bold")
        save(fig, figs / "07_shap_pd.png")
    except Exception as exc:  # pragma: no cover
        print("SHAP failed:", exc)

    # 08 refutation
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    ax = axes[0]
    ax.hist(refutation["placebo_ates"], bins=12, color="#9ca3af", label="placebo ATE (permuted CLI)")
    ax.axvline(refutation["real_ate_profit_cli"], color="#2563eb", lw=2, label="estimated ATE")
    ax.set_title("Placebo treatment")
    ax.set_xlabel("ATE on profit ($)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(refutation["subset_ates"], bins=12, color="#60a5fa", label="subset ATE (60% samples)")
    ax.axvline(refutation["real_ate_profit_cli"], color="#2563eb", lw=2, label="full-sample ATE")
    ax.set_title("Subset refutation")
    ax.set_xlabel("ATE on profit ($)")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.bar(["real\n(profit)", "negative\ncontrol", "real\n(default RR)", "placebo\n(mean)"], [
        refutation["real_ate_profit_cli"], refutation["negative_control_ate"],
        refutation["default_risk_ratio_cli_vs_hold"] - 1, refutation["placebo_ate_mean"]], color=["#2563eb", "#9ca3af", "#dc2626", "#e5e7eb"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"Refutation summary\nE-value (profit) {refutation['e_value_profit']:.2f}")
    save(fig, figs / "08_refutation.png")


def main() -> None:
    cfg = load_config()
    t0 = time.time()
    ckpt = cfg.artifacts_dir / "_causal_ctx.joblib"
    if ckpt.exists() and os.environ.get("CAUSAL_RESUME", "1") == "1":
        ctx = joblib.load(ckpt)
        print(f"[{time.time()-t0:6.1f}s] resumed fitted stage from {ckpt.name} (set CAUSAL_RESUME=0 to refit)")
    else:
        ctx = fit_stage(cfg)
        joblib.dump(ctx, ckpt, compress=1)
        print(f"[{time.time()-t0:6.1f}s] fitted stage checkpointed")
    truth, te_t, cell_tables = evaluate_truth(ctx)
    print(f"[{time.time()-t0:6.1f}s] truth evaluation done")
    refutation = run_refutations(ctx)
    print(f"[{time.time()-t0:6.1f}s] refutations done")

    make_figures(ctx, truth, refutation, te_t, cell_tables)
    print(f"[{time.time()-t0:6.1f}s] figures done")

    # ------------------------------------------------------------------ persist artifacts
    art = cfg.artifacts_dir
    base_cols = list(dict.fromkeys(["account_id", "decision_month", "applied_action", "household_member", "pd_hat", *FEATURES]))
    test_out = ctx["te"][base_cols + ["profit_riskadj", "spend_next_30d", "cash_margin", "exposure_next_30d", "default_90d"]].copy()
    for a, col in enumerate(["e_hold", "e_cli", "e_promo"]):
        test_out[col] = ctx["e_te"][:, a]
    for key, short in (("profit", "profit"), ("spend", "spend"), ("default", "default")):
        for a in range(3):
            test_out[f"cate_{short}_{a}"] = ctx["dr_te"][key].cate[:, a]
            test_out[f"cate_{short}_{a}_lo"] = ctx["dr_te"][key].cate_lo[:, a]
            test_out[f"cate_{short}_{a}_hi"] = ctx["dr_te"][key].cate_hi[:, a]
    for name, _ in (("cli_spend", A_CLI), ("cli_profit", A_CLI), ("promo_profit", A_PROMO)):
        test_out[f"cf_{name}"] = ctx["cf_test"][name]["tau"]
        test_out[f"cf_{name}_lo"] = ctx["cf_test"][name]["lo"]
        test_out[f"cf_{name}_hi"] = ctx["cf_test"][name]["hi"]
    keep_truth = ["true_e_hold", "true_e_cli", "true_e_promo", "segment", "cell", "n", "cell_tau_profit_1", "cell_tau_profit_2",
                  "cell_tau_spend_1", "cell_tau_spend_2", "true_tau_profit_1", "true_tau_profit_2", "true_tau_spend_1", "true_tau_spend_2",
                  "true_tau_pd90_1", "true_tau_pd90_2", "true_el_0", "true_el_1", "true_el_2",
                  "cell_el_0", "cell_el_1", "cell_el_2"]
    for a in range(3):  # row-level expected-loss potential outcomes (for true portfolio loss rates)
        te_t[f"true_el_{a}"] = te_t[f"el_{a}"]
    test_out = test_out.merge(te_t[["account_id", "decision_month"] + keep_truth], on=["account_id", "decision_month"])
    test_out = test_out.rename(columns={"n": "cell_n"})
    assert not test_out.columns.duplicated().any(), test_out.columns[test_out.columns.duplicated()].tolist()
    test_out.to_parquet(art / "cate_test.parquet", index=False)

    train_cols = list(dict.fromkeys(base_cols + ["profit_riskadj", "spend_next_30d", "cash_margin", "exposure_next_30d",
                                                 "default_90d", "tenure_months"]))
    train_out = ctx["tr"][train_cols].copy()
    for a in range(3):
        for key in ("profit", "spend", "default"):
            train_out[f"psi_{key}_{a}"] = ctx["psi_tr"][key][:, a]
            train_out[f"mu_{key}_{a}"] = ctx["mu_tr"][key][:, a]
    for a, col in enumerate(["e_hold", "e_cli", "e_promo"]):
        train_out[col] = ctx["e_tr"][:, a]
    for a in range(3):
        train_out[f"cate_profit_{a}"] = ctx["dr_te"]["profit"].models[2 * a].predict(ctx["X_tr"])
    tr_t = attach_truth(ctx["tr"][["account_id", "decision_month"]], cfg.warehouse_path)
    tr_keep = ["true_e_hold", "true_e_cli", "true_e_promo", "segment",
               "true_tau_profit_1", "true_tau_profit_2", "true_tau_spend_1", "true_tau_spend_2"]
    for a in range(3):
        tr_t[f"true_el_{a}"] = tr_t[f"el_{a}"]
        tr_keep.append(f"true_el_{a}")
    train_out = train_out.merge(tr_t[["account_id", "decision_month"] + tr_keep], on=["account_id", "decision_month"])
    assert not train_out.columns.duplicated().any(), train_out.columns[train_out.columns.duplicated()].tolist()
    train_out.to_parquet(art / "cate_train.parquet", index=False)

    metrics = {
        "runtime_sec": float(time.time() - t0),
        "pd_metrics": ctx["pd_metrics"],
        "propensity_metrics": ctx["e_metrics"],
        "linear_dml_spend": ctx["dml"],
        "truth_evaluation": truth,
        "refutation": {k: v for k, v in refutation.items() if k != "placebo_ates"},
        "cell_calibration_tables": {k: v.to_dict(orient="records") for k, v in cell_tables.items()},
        "features": FEATURES, "model_features": MODEL_FEATURES,
    }
    with open(art / "causal_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(
        {
            "features": FEATURES, "model_features": MODEL_FEATURES,
            "pd_model": ctx["pd_model"],
            "pd_iso": ctx["pd_iso"],
            "propensity_model": ctx["propensity_model"],
            "mu_models": ctx["mu_models"],
            "dr_profit_models": ctx["dr_te"]["profit"].models,
            "dr_spend_models": ctx["dr_te"]["spend"].models,
            "dr_default_models": ctx["dr_te"]["default"].models,
        },
        models_dir / "dashboard_models.joblib",
        compress=3,
    )
    for name, cf in ctx["forests"].items():
        joblib.dump(cf, models_dir / f"causal_forest_{name}.joblib", compress=3)
    print(f"[{time.time()-t0:6.1f}s] artifacts saved to {art}")


if __name__ == "__main__":
    main()
