"""Policy pipeline: candidate policies, off-policy evaluation, constrained optimisation, leaderboard.

Inputs (from ``run_causal.py``): ``artifacts/cate_train.parquet``, ``artifacts/cate_test.parquet``,
``models/dashboard_models.joblib`` and the dbt model panel.

Candidate policies (all evaluated on the same logged test cycles 9-11):

* ``historical``            - the logging policy (what the bank does today)
* ``heuristic_scorecard``   - traditional credit-team rules on bureau score / utilisation / tenure
* ``greedy_uplift``         - argmax DR-Learner profit CATE, no constraints (naive causal ML)
* ``dr_policy_tree``        - depth-3 interpretable policy tree learned directly for the decision
* ``lp_constrained``        - LP: expected profit s.t. promo budget, 90-day loss cap, capacity, margin floor
* ``lp_guardrails``         - LP on pessimistic (LCB) uplifts with abstain / drift-freeze guardrails
* ``oracle_*``              - know-the-truth policies (regret reference / upper bound)

Outputs: ``artifacts/policy_summary.json``, ``policy_table.parquet``, ``frontier.parquet``,
``forced_sims.parquet``, ``drift_monitor.parquet``, ``policy_tree_rules.csv``, figures 09-13 and
the trained policy tree in ``models/policy_tree.joblib``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from credit_policy_lab.config import ROOT, Config, load_config
from credit_policy_lab.modeling.data import MODEL_FEATURES, load_panel
from credit_policy_lab.pipelines.run_truth_grid import CellSpec  # noqa: F401  (documented dependency)
from credit_policy_lab.plotting import save, style
from credit_policy_lab.policy.allocation import (
    AllocationPolicy,
    greedy_action,
    heuristic_action,
    lp_action,
    tree_action,
)
from credit_policy_lab.policy.guardrails import drift_months, guardrail_masks
from credit_policy_lab.policy.ope import deterministic_policy, evaluate_policy, one_hot
from credit_policy_lab.policy.optimizer import CLI_EAD_MULT, ead_proxy
from credit_policy_lab.policy.tree import DRPolicyTree, Node
from credit_policy_lab.simulator.constants import A_CLI, A_HOLD, A_PROMO, ACTION_NAMES, N_ACTIONS
from credit_policy_lab.simulator.engine import Simulator

POLICY_LABELS = {
    "historical": "Historical logging policy",
    "heuristic_scorecard": "Scorecard heuristic",
    "greedy_uplift": "Greedy DR uplift",
    "dr_policy_tree": "DR policy tree (d=3)",
    "lp_constrained": "Constrained LP",
    "lp_guardrails": "LP + guardrails",
    "oracle_unconstrained": "Oracle (unconstrained)",
    "oracle_lp": "Oracle LP (feasible)",
}
FORCED_VARIANTS = {
    "heuristic_scorecard": "heuristic",
    "greedy_uplift": "greedy",
    "dr_policy_tree": "tree",
    "lp_constrained": "lp",
    "lp_guardrails": "lp_guard",
}
ABSTAIN_COLS = [
    ("abstain_overlap_cli", "CLI: no overlap", "#93c5fd"),
    ("abstain_cate_ci_cli", "CLI: CATE CI <= 0", "#2563eb"),
    ("abstain_overlap_promo", "Promo: no overlap", "#fcd34d"),
    ("abstain_cate_ci_promo", "Promo: CATE CI <= 0", "#d97706"),
    ("abstain_risk_pd", "PD > risk ceiling", "#dc2626"),
    ("abstain_drift", "Drift freeze", "#7c3aed"),
]


# --------------------------------------------------------------------------- scoring helpers
def score_table(df: pd.DataFrame) -> dict:
    """Score dict (cate, cate_lo, cate_default, e, pd_hat) from the cate_test artifact columns."""
    n = len(df)
    cate = np.zeros((n, N_ACTIONS))
    cate_lo = np.zeros((n, N_ACTIONS))
    cdef = np.zeros((n, N_ACTIONS))
    for a in (A_CLI, A_PROMO):
        cate[:, a] = df[f"cate_profit_{a}"].to_numpy()
        cate_lo[:, a] = df[f"cate_profit_{a}_lo"].to_numpy()
        cdef[:, a] = df[f"cate_default_{a}"].to_numpy()
    e = np.column_stack([df["e_hold"], df["e_cli"], df["e_promo"]])
    return {"cate": cate, "cate_lo": cate_lo, "cate_default": cdef, "e": e, "pd_hat": df["pd_hat"].to_numpy()}


def true_stats(df: pd.DataFrame, pi: np.ndarray) -> dict:
    """Ground-truth (simulator) incremental value per account-month and true 90-day loss rate."""
    n = len(df)
    tau = np.column_stack([np.zeros(n), df["true_tau_profit_1"], df["true_tau_profit_2"]])
    d_el = np.column_stack([np.zeros(n), df["true_el_1"] - df["true_el_0"], df["true_el_2"] - df["true_el_0"]])
    value = float((pi * tau).sum(axis=1).mean())
    el = float(df["true_el_0"].mean() + (pi * d_el).sum(axis=1).mean())
    ead = ead_proxy(df) * (1.0 + (CLI_EAD_MULT - 1.0) * pi[:, A_CLI])
    return {"true_value": value, "true_loss_rate": float(el / ead.mean()),
            "share_cli": float(pi[:, A_CLI].mean()), "share_promo": float(pi[:, A_PROMO].mean())}


def capacity_of(cfg: Config) -> float:
    return float(cfg.sim["underwriting_capacity_share"])


def guardrail_setup(te: pd.DataFrame, train_ref: pd.DataFrame, cfg: Config, history: pd.DataFrame | None = None):
    sc = score_table(te)
    drift = drift_months(train_ref, te, cfg.guardrails["psi_threshold"], cfg.guardrails["psi_warn_threshold"],
                         history=history)
    frozen = set(drift.loc[drift.status == "alert", "decision_month"].astype(int))
    eligible, reasons = guardrail_masks(te, sc["e"], sc["cate_lo"], sc["pd_hat"], cfg.guardrails["min_propensity"],
                                        cfg.guardrails["max_pd_risk"], frozen_months=frozen)
    return sc, drift, eligible, reasons


def candidate_policies(te: pd.DataFrame, sc: dict, tree_dict: dict, eligible: np.ndarray, cfg: Config) -> dict[str, dict]:
    n = len(te)
    cap = capacity_of(cfg)
    loss_cap = cfg.constraints["max_portfolio_loss_rate"]
    promo_share = cfg.constraints["max_promo_share"]
    X = te[MODEL_FEATURES].to_numpy()
    pol: dict[str, dict] = {}

    e_true = np.column_stack([te["true_e_hold"], te["true_e_cli"], te["true_e_promo"]])
    pol["historical"] = {"pi": e_true / e_true.sum(axis=1, keepdims=True)}
    pol["heuristic_scorecard"] = {"pi": one_hot(heuristic_action(te))}
    pol["greedy_uplift"] = {"pi": one_hot(greedy_action(sc["cate"]))}
    pol["dr_policy_tree"] = {"pi": one_hot(tree_action(tree_dict, X))}
    a, diag = lp_action(te, sc, np.ones((n, N_ACTIONS), bool), loss_cap, promo_share, False, cfg.sim["lgd"], cap)
    pol["lp_constrained"] = {"pi": one_hot(a), "diag": diag}
    a, diag = lp_action(te, sc, eligible, loss_cap, promo_share, True, cfg.sim["lgd"], cap)
    pol["lp_guardrails"] = {"pi": one_hot(a), "diag": diag}

    true_vals = np.column_stack([np.zeros(n), te["true_tau_profit_1"], te["true_tau_profit_2"]])
    pol["oracle_unconstrained"] = {"pi": deterministic_policy(true_vals)}
    tsc = {"cate": true_vals, "cate_lo": true_vals, "cate_default": sc["cate_default"], "e": sc["e"], "pd_hat": sc["pd_hat"]}
    a, diag = lp_action(te, tsc, np.ones((n, N_ACTIONS), bool), loss_cap, promo_share, False, cfg.sim["lgd"], cap)
    pol["oracle_lp"] = {"pi": one_hot(a), "diag": diag}
    return pol


def ope_table(te: pd.DataFrame, mu: np.ndarray, pol: dict, seed: int, n_boot: int) -> pd.DataFrame:
    y = te["profit_riskadj"].to_numpy()
    a = te["applied_action"].to_numpy(int)
    e = np.column_stack([te["e_hold"], te["e_cli"], te["e_promo"]])
    strata = te["decision_month"].to_numpy()
    hold_pi = np.zeros((len(te), N_ACTIONS))
    hold_pi[:, A_HOLD] = 1.0
    rows = []
    for name, p in pol.items():
        res = evaluate_policy(y, a, e, p["pi"], mu, strata=strata, n_boot=n_boot, seed=seed, baseline_pi=hold_pi)
        row = {"policy": name, **res.as_dict(), **true_stats(te, p["pi"])}
        row["ope_error"] = res.dr - row["true_value"]
        rows.append(row)
    out = pd.DataFrame(rows)
    out["rank_true"] = out["true_value"].rank(ascending=False).astype(int)
    out["rank_ope_dr"] = out["dr"].rank(ascending=False).astype(int)
    return out


# --------------------------------------------------------------------------- frontier
def efficient_frontier(te, sc, cfg: Config, caps: list[float], promos: list[float]) -> pd.DataFrame:
    n = len(te)
    cap = capacity_of(cfg)
    rows = []
    for lc in caps:
        a, diag = lp_action(te, sc, np.ones((n, N_ACTIONS), bool), lc, cfg.constraints["max_promo_share"], False, cfg.sim["lgd"], cap)
        rows.append({"kind": "loss-cap sweep", "loss_cap": lc, "promo_share": cfg.constraints["max_promo_share"],
                     "lp_objective": diag["lp_objective"], **true_stats(te, one_hot(a))})
    for pr in promos:
        a, diag = lp_action(te, sc, np.ones((n, N_ACTIONS), bool), cfg.constraints["max_portfolio_loss_rate"], pr, False, cfg.sim["lgd"], cap)
        rows.append({"kind": "promo-budget sweep", "loss_cap": cfg.constraints["max_portfolio_loss_rate"], "promo_share": pr,
                     "lp_objective": diag["lp_objective"], **true_stats(te, one_hot(a))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- forced simulations
def _forced_run(args: tuple) -> dict:
    """One forced full-portfolio simulation (policy variant x seed). Top-level for joblib."""
    pol_name, variant, seed, cfg, calib, tree_dict, train_ref, models_path = args
    d0, d1 = cfg.sim["decision_months"]
    sim = Simulator(cfg, calib, seed=cfg.seed + seed)
    policy = None
    if variant is not None:
        policy = AllocationPolicy(
            models_path, sim.pop.accounts_frame(), train_ref, variant=variant, tree_dict=tree_dict,
            loss_cap=cfg.constraints["max_portfolio_loss_rate"], promo_share=cfg.constraints["max_promo_share"],
            lgd=cfg.sim["lgd"], guard_cfg=cfg.guardrails, psi_alert=cfg.guardrails["psi_threshold"],
            capacity_share=capacity_of(cfg),
        )
    # rollout after the training window: cycles 2-5 keep the logging policy, the new policy
    # takes over from cycle 6 (the 90-day embargo); test value is read on cycles 9-11
    res = sim.run(forced_policy=policy, store_gt=False, collect_panel=True, forced_start_month=6)
    ms = res.monthly_summary
    test_ms = ms[(ms["month"] >= d1 - 2) & (ms["month"] <= d1)]  # decision cycles 9-11 only
    assert len(test_ms) == 3
    profit = float(test_ms["total_profit_ra"].mean())
    ead = float(test_ms["total_ead"].mean())
    return {
        "policy": pol_name, "seed": seed,
        "value": float(test_ms["mean_profit_per_active"].mean()),
        "total_profit": profit,
        "total_ead": ead,
        "margin_per_1k_ead": profit / ead * 1_000,
        "loss_rate": float((test_ms["total_el"] / test_ms["total_ead"]).mean()),
        "cli_share": float(test_ms["cli_share"].mean()),
        "promo_share": float(test_ms["promo_share"].mean()),
        "mean_grant_prob": float(test_ms["grant_prob"].mean()),
        "mean_congestion": float(test_ms["congestion"].mean()),
    }


def forced_simulations(cfg: Config, calib: dict, tree_dict: dict | None, seeds: list[int],
                       train_ref: pd.DataFrame, models_path: Path, n_jobs: int = 5) -> pd.DataFrame:
    """All (policy, seed) runs in parallel worker processes (seeds are independent CRN streams)."""
    from joblib import Parallel, delayed

    variants = dict(FORCED_VARIANTS)
    variants["historical"] = None
    tasks = [(name, variants[name], s, cfg, calib, tree_dict, train_ref, models_path)
             for name in variants for s in seeds]
    rows = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_forced_run)(t) for t in tasks)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def _draw_node(ax, node: Node, tree: DRPolicyTree, x0: float, x1: float, y: float) -> None:
    xm = (x0 + x1) / 2
    if node.is_leaf:
        color = {A_HOLD: "#e5e7eb", A_CLI: "#dbeafe", A_PROMO: "#fef3c7"}[node.action]
        ax.text(xm, y, f"{ACTION_NAMES[node.action]}\nn={node.n:,} ({node.n / tree.root.n:.0%})\nDR value {node.value:+.2f}",
                ha="center", va="center", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.45", fc=color, ec="#374151"))
        return
    assert node.feature is not None and node.left is not None and node.right is not None
    label = f"{tree.feature_names[node.feature]}\n<= {node.threshold:.4g}"  # type: ignore[union-attr]
    ax.text(xm, y, label, ha="center", va="center", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#6b7280"))
    half = (x1 - x0) / 4
    ax.plot([xm, xm - half], [y - 0.05, y - 0.09], color="#6b7280")
    ax.plot([xm, xm + half], [y - 0.05, y - 0.09], color="#6b7280")
    _draw_node(ax, node.left, tree, x0, xm, y - 0.14)
    _draw_node(ax, node.right, tree, xm, x1, y - 0.14)


def fig_tree(tree: DRPolicyTree, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.axis("off")
    _draw_node(ax, tree.root, tree, 0, 1, 0.95)  # type: ignore[arg-type]
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.05, 1.05)
    ax.set_title("Interpretable DR policy tree: each leaf prescribes one portfolio action (learned on cycles 2-5)", loc="left")
    save(fig, path)


def fig_leaderboard(tab: pd.DataFrame, path: Path) -> None:
    t = tab.iloc[::-1].reset_index(drop=True)
    ypos = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.barh(ypos, t["ope_error"], height=0.5, color="#c7d2fe", label="OPE (DR) error vs truth")
    ax.errorbar(t["dr"], ypos, xerr=[t["dr"] - t["dr_lo"], t["dr_hi"] - t["dr"]], fmt="s", color="#2563eb", ecolor="#2563eb",
                capsize=3, label="OPE (DR) 95% stratified bootstrap CI", ms=5)
    ax.plot(t["true_value"], ypos, "o", color="#111827", ms=6, label="True value (simulator)", zorder=5)
    ax.axvline(0, color="#9ca3af", lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels([POLICY_LABELS[p] for p in t["policy"]])
    ax.set_xlabel("Incremental risk-adjusted profit per account-month vs hold (NT$)")
    ax.set_title("Policy leaderboard: off-policy estimates vs ground truth (test cycles 9-11)", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, path)


def fig_frontier(fr: pd.DataFrame, cfg: Config, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    a = fr[fr.kind == "loss-cap sweep"]
    axes[0].plot(a["true_loss_rate"] * 100, a["true_value"], "o-", color="#059669")
    for _, r in a.iterrows():
        axes[0].annotate(f"cap {r.loss_cap * 100:.1f}%", (r.true_loss_rate * 100, r.true_value), fontsize=7.5,
                         xytext=(4, -10), textcoords="offset points")
    axes[0].set_xlabel("Realised 90-day loss rate (% of exposure)")
    axes[0].set_ylabel("True incremental profit / account-month (NT$)")
    axes[0].set_title("Loss-cap sweep: profit vs realised risk", loc="left")
    b = fr[fr.kind == "promo-budget sweep"]
    axes[1].plot(b["promo_share"] * 100, b["true_value"], "o-", color="#d97706", label="True incremental profit")
    for _, r in b.iterrows():
        axes[1].annotate(f"{r.share_promo:.1%}", (r.promo_share * 100, r.true_value), fontsize=7.5, xytext=(4, -10),
                         textcoords="offset points")
    axes[1].set_xlabel("Promo budget (% of active accounts / cycle)")
    axes[1].set_ylabel("NT$ / account-month")
    axes[1].set_title("Promo-budget sweep (labels: promo share used)", loc="left")
    axes[1].legend(fontsize=8.5)
    fig.suptitle(f"Efficient frontier of the constrained LP (nominal loss cap {cfg.constraints['max_portfolio_loss_rate']:.1%})",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, path)


def fig_guardrails(drift: pd.DataFrame, reasons: pd.DataFrame, te: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    colors = ["#dc2626" if s == "alert" else "#f59e0b" if s == "warn" else "#059669" for s in drift["status"]]
    axes[0].bar(drift["decision_month"].astype(str), drift["max_psi"], color=colors)
    axes[0].axhline(0.2, color="#111827", ls="--", lw=0.9, label="alert: freeze non-hold actions")
    axes[0].axhline(0.1, color="#6b7280", ls=":", lw=0.9, label="warn")
    axes[0].set_title("Drift monitor: max PSI of key features vs training window", loc="left")
    axes[0].set_xlabel("Decision cycle")
    axes[0].legend(fontsize=8)
    m = pd.concat([te["decision_month"].reset_index(drop=True), reasons.reset_index(drop=True)], axis=1).groupby("decision_month")[
        [c for c, _, _ in ABSTAIN_COLS]].mean() * 100
    bottom = np.zeros(len(m))
    for col, lab, c in ABSTAIN_COLS:
        axes[1].bar(m.index.astype(str), m[col], bottom=bottom, label=lab, color=c)
        bottom += m[col].to_numpy()
    axes[1].set_title("Abstain triggers per cycle (% of accounts)", loc="left")
    axes[1].set_xlabel("Decision cycle")
    axes[1].legend(fontsize=7.2, loc="upper left", ncol=2)
    save(fig, path)


def fig_interference(tab: pd.DataFrame, forced: pd.DataFrame, path: Path) -> None:
    g = forced.groupby("policy")["value_incremental"]
    f = pd.DataFrame({"forced": g.mean(), "forced_se": g.std().fillna(0.0) / np.sqrt(g.count())})
    m = tab.set_index("policy").loc[f.index, ["dr", "true_value"]].join(f).reset_index()
    pct = forced.groupby("policy")[["total_profit_uplift_pct", "ead_growth_pct", "margin_per_1k_ead", "loss_rate"]].mean()
    pct["profit_pct_se"] = forced.groupby("policy")["total_profit_uplift_pct"].std().fillna(0.0) / np.sqrt(
        forced.groupby("policy")["total_profit_uplift_pct"].count())
    m = m.join(pct, on="policy")
    x = np.arange(len(m))
    w = 0.27
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.55, 1]})
    ax.bar(x - w, m["true_value"], w, color="#111827", label="Simulator truth, no interference (OPE target)")
    ax.bar(x, m["dr"], w, color="#60a5fa", label="OPE (DR) on logged data")
    ax.bar(x + w, m["forced"], w, yerr=m["forced_se"], color="#059669", capsize=3,
           label="Forced full-portfolio rollout from cycle 6 (truth with interference)")
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABELS[p] for p in m["policy"]], rotation=10)
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.set_ylabel("NT$ per account-month vs hold")
    ax.set_title("User-level view: OPE / A-B test target", loc="left")
    ax.legend(fontsize=8.0, loc="upper left")
    ax2.bar(x - 0.18, m["total_profit_uplift_pct"] * 100, 0.34, yerr=m["profit_pct_se"] * 100, capsize=3,
            color="#059669", label="Total portfolio profit vs logging policy")
    ax2.bar(x + 0.18, m["ead_growth_pct"] * 100, 0.34, color="#f59e0b", alpha=0.85, label="Total portfolio EAD")
    lo = min(-15.0, float((m["ead_growth_pct"] * 100).min()) - 4)
    hi = float(max((m["total_profit_uplift_pct"] * 100).max(), (m["ead_growth_pct"] * 100).max())) + 9
    for i, r in enumerate(m.itertuples()):
        ax2.annotate(f"margin {r.margin_per_1k_ead:.1f}\nloss {r.loss_rate:.1%}", (i, lo + 0.5), ha="center", va="bottom",
                     fontsize=6.8, color="#374151")
    ax2.set_xticks(x)
    ax2.set_xticklabels([POLICY_LABELS[p].replace(" ", "\n", 1) for p in m["policy"]], fontsize=7.5)
    ax2.axhline(0, color="#9ca3af", lw=0.8)
    ax2.set_ylim(lo, hi)
    ax2.set_ylabel("Change vs logging policy (%)")
    ax2.set_title("Portfolio view: cycles 9-11, 3 seeds (NT$ / 1k EAD, 90-day loss)", loc="left")
    ax2.legend(fontsize=8.0, loc="upper right")
    fig.suptitle("Interference and path effects: single-step OPE misses limit compounding and cannibalisation",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, path)


# --------------------------------------------------------------------------- main
def main(config_path: str | None = None) -> None:
    style()
    t0 = time.time()
    cfg = load_config(config_path)
    art = cfg.artifacts_dir
    figs = cfg.figures_dir
    models_path = ROOT / "models" / "dashboard_models.joblib"
    with open(cfg.calibration_path) as f:
        calib = json.load(f)

    tr = pd.read_parquet(art / "cate_train.parquet")
    te = pd.read_parquet(art / "cate_test.parquet").reset_index(drop=True)
    print(f"[{time.time() - t0:6.1f}s] panels: train {len(tr):,} / test {len(te):,}")

    bundle = joblib.load(models_path)
    X_te = te[MODEL_FEATURES].to_numpy()
    mu_te = np.column_stack([bundle["mu_models"]["profit"][a].predict(X_te) for a in range(N_ACTIONS)])

    # ---------------- interpretable policy tree (train window)
    X_tr = tr[MODEL_FEATURES].to_numpy()
    psi = np.column_stack([tr["psi_profit_0"], tr["psi_profit_1"], tr["psi_profit_2"]])
    tree = DRPolicyTree(MODEL_FEATURES, max_depth=cfg.policy_cfg["tree_depth"], min_leaf=2500, seed=cfg.seed).fit(X_tr, psi)
    tree_dict = tree.to_dict()
    joblib.dump({"tree": tree_dict, "features": MODEL_FEATURES}, ROOT / "models" / "policy_tree.joblib")
    rules = pd.DataFrame(tree.rules_table())
    rules.to_csv(art / "policy_tree_rules.csv", index=False)
    print(f"[{time.time() - t0:6.1f}s] policy tree fitted ({len(tree.leaves())} leaves)")
    print(rules[["rule", "action", "share", "dr_value_hold", "dr_value_cli", "dr_value_promo"]].round(3).to_string(index=False))

    # ---------------- guardrails / drift
    panel = load_panel(cfg.warehouse_path)
    train_ref = panel[panel.split == "train"]
    from credit_policy_lab.policy.guardrails import DRIFT_FEATURES

    train_ref[DRIFT_FEATURES].reset_index(drop=True).to_parquet(art / "train_ref.parquet", index=False)
    history = panel[panel.split == "embargo"][["decision_month", *DRIFT_FEATURES]]  # feature-only history (no outcomes)
    sc_te, drift, eligible, reasons = guardrail_setup(te, train_ref, cfg, history=history)
    drift.to_parquet(art / "drift_monitor.parquet", index=False)
    print(drift[["decision_month", "max_psi", "max_psi_feature", "status"]].round(3).to_string(index=False))

    # ---------------- candidate policies + OPE
    pol = candidate_policies(te, sc_te, tree_dict, eligible, cfg)
    tab = ope_table(te, mu_te, pol, cfg.seed, cfg.policy_cfg["n_bootstrap"])
    tab["n"] = len(te)
    print(f"[{time.time() - t0:6.1f}s] OPE done")
    print(tab[["policy", "dr", "dr_lo", "dr_hi", "n_eff", "true_value", "ope_error", "true_loss_rate", "share_cli", "share_promo"]].round(3).to_string(index=False))

    # ---------------- efficient frontier
    fr = efficient_frontier(te, sc_te, cfg, cfg.policy_cfg["frontier_loss_caps"], cfg.policy_cfg["frontier_promo_shares"])
    fr.to_parquet(art / "frontier.parquet", index=False)

    # ---------------- forced full-portfolio simulations (truth *with* interference)
    seeds = [101, 202, 303]
    forced = forced_simulations(cfg, calib, tree_dict, seeds, train_ref, models_path)
    print(f"[{time.time() - t0:6.1f}s] forced sims done: {len(forced)} runs")
    # convert absolute profit levels to incremental vs the historical simulation with the same seed
    hist_by_seed = forced.loc[forced.policy == "historical"].set_index("seed")["value"]
    forced["value_incremental"] = forced["value"] - forced["seed"].map(hist_by_seed)
    forced["total_profit_uplift_pct"] = forced["total_profit"] / forced["seed"].map(
        forced.loc[forced.policy == "historical"].set_index("seed")["total_profit"]) - 1.0
    forced["ead_growth_pct"] = forced["total_ead"] / forced["seed"].map(
        forced.loc[forced.policy == "historical"].set_index("seed")["total_ead"]) - 1.0
    forced.to_parquet(art / "forced_sims.parquet", index=False)

    agg_cols = ["value_incremental", "total_profit_uplift_pct", "ead_growth_pct", "margin_per_1k_ead", "loss_rate"]
    fm_mean, fm_std = forced.groupby("policy")[agg_cols].mean(), forced.groupby("policy")[agg_cols].std()
    for col in agg_cols:
        tab[f"forced_{col}"] = tab["policy"].map(fm_mean[col])
        tab[f"forced_{col}_std"] = tab["policy"].map(fm_std[col]).fillna(0.0)
    tab["forced_value"] = tab["forced_value_incremental"]
    tab["forced_std"] = tab["forced_value_incremental_std"]
    tab["interference_gap"] = tab["dr"] - tab["forced_value"]
    tab["rank_forced"] = tab["forced_value"].rank(ascending=False)
    tab.to_parquet(art / "policy_table.parquet", index=False)

    # ---------------- figures
    fig_tree(tree, figs / "09_policy_tree.png")
    fig_leaderboard(tab, figs / "10_policy_leaderboard.png")
    fig_frontier(fr, cfg, figs / "11_efficient_frontier.png")
    fig_guardrails(drift, reasons, te, figs / "12_guardrails.png")
    fig_interference(tab, forced, figs / "13_interference.png")
    print(f"[{time.time() - t0:6.1f}s] figures saved")

    # ---------------- summary for README / dashboard / memo
    get = lambda name, col: float(tab.loc[tab.policy == name, col].iloc[0])  # noqa: E731
    oracle, hist = get("oracle_lp", "true_value"), get("historical", "true_value")
    lp_g = get("lp_guardrails", "true_value")
    summary = {
        "runtime_sec": time.time() - t0,
        "n_test_rows": len(te),
        "leaderboard": tab.to_dict(orient="records"),
        "forced_sims": {p: {**{f"{c}_mean": float(fm_mean.loc[p, c]) for c in agg_cols},
                            **{f"{c}_std": float(fm_std.loc[p, c]) for c in agg_cols}} for p in fm_mean.index},
        "forced_sim_rollout_month": 6,
        "oracle_incremental_value": oracle,
        "historical_incremental_value": hist,
        "lp_guard_capture_of_oracle_gain": float((lp_g - hist) / (oracle - hist)) if oracle > hist else None,
        "lp_guard_forced_uplift": float(tab.loc[tab.policy == "lp_guardrails", "forced_value"].iloc[0] - tab.loc[tab.policy == "historical", "forced_value"].iloc[0]),
        "lp_guard_forced_profit_uplift_pct": float(tab.loc[tab.policy == "lp_guardrails", "forced_total_profit_uplift_pct"].iloc[0]),
        "lp_guard_forced_ead_growth_pct": float(tab.loc[tab.policy == "lp_guardrails", "forced_ead_growth_pct"].iloc[0]),
        "lp_guard_forced_margin_per_1k_ead": float(tab.loc[tab.policy == "lp_guardrails", "forced_margin_per_1k_ead"].iloc[0]),
        "historical_forced_margin_per_1k_ead": float(tab.loc[tab.policy == "historical", "forced_margin_per_1k_ead"].iloc[0]),
        "historical_forced_profit_per_active": float(tab.loc[tab.policy == "historical", "forced_value"].iloc[0]),
        "lp_guard_forced_profit_per_active": float(tab.loc[tab.policy == "lp_guardrails", "forced_value"].iloc[0]),
        "policy_tree_rules": rules.to_dict(orient="records"),
        "drift": drift[["decision_month", "max_psi", "max_psi_feature", "status"]].to_dict(orient="records"),
        "abstain_rates": {c: float(reasons[c].mean()) for c in reasons.columns if c.startswith("abstain")},
        "frontier": fr.to_dict(orient="records"),
        "constraints": cfg.constraints,
    }
    with open(art / "policy_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"[{time.time() - t0:6.1f}s] saved {art / 'policy_summary.json'}")


if __name__ == "__main__":
    main()
