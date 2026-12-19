"""Credit Policy Lab - interactive dashboard.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# committed, lightweight bundle written by `python -m credit_policy_lab.pipelines.export_dashboard`
ART = ROOT / "artifacts" / "dashboard"
FIGS = ROOT / "reports" / "figures"

st.set_page_config(page_title="Credit Policy Lab", layout="wide", page_icon=":credit_card:")

CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1280px;}
  .kpi {background:#f8fafc; border:1px solid #e5e7eb; border-radius:10px; padding:14px 16px;}
  .kpi h4 {margin:0 0 4px 0; font-size:0.78rem; color:#6b7280; text-transform:uppercase; letter-spacing:.04em;}
  .kpi .v {font-size:1.55rem; font-weight:700; color:#111827;}
  .kpi .s {font-size:0.8rem; color:#6b7280;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

POLICY_LABELS = {
    "historical": "Historical logging policy", "heuristic_scorecard": "Scorecard heuristic",
    "greedy_uplift": "Greedy DR uplift", "dr_policy_tree": "DR policy tree (d=3)",
    "lp_constrained": "Constrained LP", "lp_guardrails": "LP + guardrails",
    "oracle_unconstrained": "Oracle (unconstrained)", "oracle_lp": "Oracle LP (feasible)",
}


def need(*files: Path) -> bool:
    missing = [f for f in files if not f.exists()]
    if missing:
        st.error("Missing artifacts: " + ", ".join(str(m) for m in missing) +
                 ". Run `make all` (or `make bundle` to re-export from existing artifacts).")
        return True
    return False


@st.cache_data(show_spinner="Loading artifacts...")
def load_summary():
    with open(ART / "policy_summary.json") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_table():
    return pd.read_parquet(ART / "policy_table.parquet")


@st.cache_data(show_spinner=False)
def load_frontier():
    return pd.read_parquet(ART / "frontier.parquet")


@st.cache_data(show_spinner="Sampling test panel...")
def load_panel_sample(n: int = 9000, seed: int = 0) -> pd.DataFrame:
    df = pd.read_parquet(ART / "cate_test_sample.parquet")
    rng = np.random.default_rng(seed)
    take = []
    for _, g in df.groupby("decision_month"):
        take.append(g.sample(min(len(g), n // 3), random_state=int(rng.integers(1e9))))
    return pd.concat(take).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_metrics():
    with open(ART / "causal_metrics.json") as f:
        return json.load(f)


@st.cache_data(show_spinner="Solving LP...")
def solve_policy(_df: pd.DataFrame, loss_cap: float, promo_share: float, pessimistic: bool, guard: bool,
                 seed: int) -> dict:
    from credit_policy_lab.pipelines.run_policy import score_table, true_stats
    from credit_policy_lab.policy.allocation import lp_action
    from credit_policy_lab.policy.guardrails import drift_months, guardrail_masks
    from credit_policy_lab.policy.ope import one_hot

    df = _df.copy()
    sc = score_table(df)
    frozen = set()
    if guard:
        ref = pd.read_parquet(ART / "train_ref.parquet")
        drift = drift_months(ref, df, 0.2)
        frozen = set(drift.loc[drift.status == "alert", "decision_month"].astype(int))
    eligible, reasons = guardrail_masks(df, sc["e"], sc["cate_lo"], sc["pd_hat"], 0.02, 0.15, frozen_months=frozen)
    elig = eligible if guard else np.ones((len(df), 3), bool)
    a, diag = lp_action(df, sc, elig, loss_cap, promo_share, pessimistic, 0.85, capacity_share=0.30)
    stats = true_stats(df, one_hot(a))
    stats.update({k: v for k, v in diag.items() if k in ("lp_objective", "rounded_objective")})
    stats["abstain_share"] = float((~elig[:, 1:].any(axis=1)).mean()) if guard else 0.0
    return stats


# ---------------------------------------------------------------------------- charts
def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><h4>{label}</h4><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def leaderboard_fig(tab: pd.DataFrame) -> go.Figure:
    t = tab.iloc[::-1].reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["ope_error"], y=[POLICY_LABELS[p] for p in t.policy], orientation="h",
                         marker_color="#c7d2fe", name="OPE error vs truth"))
    fig.add_trace(go.Scatter(x=t["dr"], y=[POLICY_LABELS[p] for p in t.policy], mode="markers",
                             marker=dict(symbol="square", size=9, color="#2563eb"),
                             error_x=dict(array=t.dr_hi - t.dr, arrayminus=t.dr - t.dr_lo),
                             name="OPE (DR) 95% CI"))
    fig.add_trace(go.Scatter(x=t["true_value"], y=[POLICY_LABELS[p] for p in t.policy], mode="markers",
                             marker=dict(size=10, color="#111827"), name="True value"))
    fig.add_vline(x=0, line_color="#9ca3af", line_width=1)
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.18),
                      xaxis_title="Incremental profit per account-month vs hold (NT$)")
    return fig


# ---------------------------------------------------------------------------- pages
def page_overview():
    s = load_summary()
    tab = load_table()
    st.title("Credit Policy Lab")
    st.caption("Dynamic credit-limit and promotional-APR policy under risk, cannibalisation and interference "
               "- causal inference, off-policy evaluation and production ML on a UCI-calibrated simulator with ground truth.")
    lg = tab.set_index("policy")
    st.markdown("#### Headline results (test cycles 9-11, 114k account-months)")
    c = st.columns(4)
    uplift = float(lg.loc["lp_guardrails", "dr"] - lg.loc["historical", "dr"])
    kpi(c[0], "LP + guardrails uplift vs today (OPE)", f"{uplift:+.2f} NT$", "per account-month, DR estimate")
    cap = s.get("lp_guard_capture_of_oracle_gain")
    kpi(c[1], "Capture of feasible-oracle gain", f"{cap:.0%}" if cap is not None else "n/a", "vs constrained oracle LP")
    fu = s.get("lp_guard_forced_uplift")
    kpi(c[2], "Forced full-portfolio uplift", f"{fu:+.2f} NT$" if fu is not None else "n/a", "6-cycle rollout vs today, 3 seeds")
    gap = float(lg.loc["lp_guardrails", "interference_gap"]) if "interference_gap" in lg else np.nan
    kpi(c[3], "User-level OPE vs portfolio truth", f"{gap:+.2f} NT$" if not np.isnan(gap) else "n/a", "interference gap (LP + guardrails)")
    st.plotly_chart(leaderboard_fig(tab), width="stretch")
    st.markdown("#### Policy leaderboard")
    show = tab[["policy", "dr", "dr_lo", "dr_hi", "n_eff", "true_value", "true_loss_rate", "share_cli", "share_promo",
                "forced_value", "rank_true", "rank_ope_dr"]].copy()
    show["policy"] = show["policy"].map(POLICY_LABELS)
    st.dataframe(show.round(3), width="stretch", hide_index=True)
    st.info("True value = simulator ground truth without interference (the OPE target). Forced value = full-portfolio "
            "simulation with underwriting capacity and household interference. Read the interference gap as "
            "'what a user-level A/B test or OPE would claim minus what the portfolio actually earns'. Single-step rankings "
            "do not transfer: over six cycles the conservative scorecard beats every ML policy.")


def page_policy_lab():
    st.title("Constrained policy lab")
    st.caption("Move the risk cap and promo budget: the LP re-allocates CLIs and promos across a stratified sample of the "
               "test panel, and every KPI is scored on simulator ground truth.")
    df = load_panel_sample()
    fr = load_frontier()
    col1, col2, col3, col4 = st.columns([1.2, 1, 1, 1])
    loss_cap = col1.slider("90-day portfolio loss cap", 0.016, 0.026, 0.022, 0.001, format="%.3f")
    promo = col2.slider("Promo budget (% accounts / cycle)", 0.02, 0.16, 0.12, 0.01)
    pessimistic = col3.toggle("Pessimistic (CATE lower bound)", value=True)
    guard = col4.toggle("Guardrails + drift freeze", value=True)
    res = solve_policy(df, loss_cap, promo, pessimistic, guard, 0)
    tab = load_table().set_index("policy")
    base = float(tab.loc["historical", "dr"])
    k = st.columns(5)
    kpi(k[0], "Incremental profit / account-month", f"{res['true_value']:+.2f} NT$", f"vs today: {res['true_value'] - base:+.2f}")
    kpi(k[1], "Realised 90-day loss rate", f"{res['true_loss_rate']:.2%}", f"cap {loss_cap:.2%}")
    kpi(k[2], "CLI share", f"{res['share_cli']:.1%}", "of active accounts")
    kpi(k[3], "Promo share", f"{res['share_promo']:.1%}", f"budget {promo:.0%}")
    kpi(k[4], "Guardrail abstain", f"{res['abstain_share']:.1%}", "of accounts (if enabled)")
    a = fr[fr.kind == "loss-cap sweep"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a.true_loss_rate * 100, y=a.true_value, mode="lines+markers+text",
                             text=[f"cap {c:.1%}" for c in a.loss_cap], textposition="top center",
                             line=dict(color="#059669"), name="Frontier (promo 12%, LCB off)"))
    fig.add_trace(go.Scatter(x=[res["true_loss_rate"] * 100], y=[res["true_value"]], mode="markers",
                             marker=dict(size=16, color="#d97706", symbol="star"), name="Your setting"))
    fig.update_layout(height=420, xaxis_title="Realised 90-day loss rate (% exposure)", yaxis_title="True incremental profit (NT$)",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")


def page_cate():
    st.title("CATE recovery and overlap")
    m = load_metrics()
    te = load_panel_sample(n=18000, seed=3)
    te["segment"].astype(str)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(te.sample(6000, random_state=0), x="cate_profit_1", y="true_tau_profit_1", color="segment",
                         opacity=0.45, labels={"cate_profit_1": "DR-Learner CATE (CLI)", "true_tau_profit_1": "True CATE (CLI)"},
                         title="CLI profit CATE: estimate vs truth")
        lim = np.percentile(te["true_tau_profit_1"], [0.5, 99.5])
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="#6b7280"), name="y = x"))
        fig.update_layout(height=440, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.scatter(te.sample(6000, random_state=1), x="cate_profit_2", y="true_tau_profit_2", color="segment",
                         opacity=0.45, labels={"cate_profit_2": "DR-Learner CATE (promo)", "true_tau_profit_2": "True CATE (promo)"},
                         title="Promo profit CATE: estimate vs truth")
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="#6b7280"), name="y = x"))
        fig.update_layout(height=440, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    st.markdown("#### Propensity overlap (estimated behaviour policy)")
    te["applied"] = te["applied_action"].map({0: "hold", 1: "CLI", 2: "promo"})
    fig = px.histogram(te, x="e_cli", color="applied", barmode="overlay", nbins=60, opacity=0.6,
                       title="Estimated propensity for CLI, by logged action")
    fig.update_layout(height=360, margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    pdm = m["pd_metrics"]["calibrated_test"]
    raw = m["pd_metrics"]["raw_test"]
    st.markdown(f"#### PD calibration (test): Brier raw {raw['brier']:.4f} -> calibrated {pdm['brier']:.4f}, "
                f"ECE {raw['ece']:.4f} -> {pdm['ece']:.4f}, Gini {pdm['gini']:.3f}")


def page_tree():
    st.title("Interpretable policy tree")
    st.caption("Depth-limited tree whose splits maximise the DR-estimated value of the induced action policy "
               "(not a regression on CATEs).")
    img = FIGS / "09_policy_tree.png"
    if img.exists():
        st.image(str(img), width="stretch")
    rules = pd.read_csv(ART / "policy_tree_rules.csv")
    st.dataframe(rules.round(3), width="stretch", hide_index=True)


def page_experiments():
    st.title("Experimentation lab")
    tabs = st.tabs(["SRM guards", "CUPED / ML-CUPED", "Switchback vs A/B"])
    with tabs[0]:
        if (FIGS / "15_srm.png").exists():
            st.image(str(FIGS / "15_srm.png"), width="stretch")
        with open(ART / "experiments.json") as f:
            e = json.load(f)
        rows = [{"scenario": k, **{kk: vv for kk, vv in v.items() if kk in
                                   ("treat_share", "p_overall", "srm_overall", "srm_any_dimension", "metric_read_allowed", "naive_lift_rel")}}
                for k, v in e["srm"].items()]
        st.dataframe(pd.DataFrame(rows).round(5), width="stretch", hide_index=True)
    with tabs[1]:
        if (FIGS / "14_cuped.png").exists():
            st.image(str(FIGS / "14_cuped.png"), width="stretch")
        with open(ART / "experiments.json") as f:
            e = json.load(f)
        st.dataframe(pd.DataFrame(e["cuped"]["table"]).round(2), width="stretch", hide_index=True)
    with tabs[2]:
        if (FIGS / "16_switchback.png").exists():
            st.image(str(FIGS / "16_switchback.png"), width="stretch")
        with open(ART / "experiments.json") as f:
            e = json.load(f)
        st.dataframe(pd.DataFrame(e["switchback"]["summary"]).round(3), width="stretch", hide_index=True)


def page_methods():
    st.title("Methods")
    st.markdown(
        """
**Identification.** Treatment assignment is observational; we estimate the multi-action conditional average
treatment effect (CATE) of `cli_plus_15pct` and `promo_apr_6m` vs `hold_limit` under ignorability given the
point-in-time feature set (dbt contract, leakage-tested).

**Nuisances.** Cross-fitted LightGBM for E[Y|x,a], multiclass LightGBM for the behaviour propensity e(a|x) with ECE
diagnostics, isotonic-recalibrated PD model (Brier, ECE, KS, Gini).

**CATE.** DR-Learner on AIPW scores (honest 2-fold cross-fitting for SEs) and CausalForestDML for CLI spend and
profit; LinearDML for the spend ATE. Evaluated against the simulator's true CATEs (PEHE, weighted Spearman,
calibration tables). Refutations: placebo treatment, subset refutation, E-value.

**Off-policy evaluation.** IPW, SNIS, DR with propensity clipping (1/0.02) and 99% weight trimming, Kish N_eff and
stratified bootstrap CIs (by cycle).

**Policy learning.** Depth-limited DR policy tree (greedy split search maximising DR policy value); LP relaxation with
per-account, promo-budget, 90-day incremental loss-budget and underwriting-capacity constraints, greedy feasible
rounding; pessimistic (LCB) values and abstain rules (overlap, CATE CI <= 0, PD ceiling, PSI drift freeze).

**Truth.** The simulator logs true potential outcomes and logging propensities for all three actions; forced full-
portfolio simulations with common random numbers measure policy value *with* interference (capacity queue,
household displacement).
        """
    )


PAGES = {"Overview": page_overview, "Policy lab": page_policy_lab, "CATE & overlap": page_cate,
         "Policy tree": page_tree, "Experiments": page_experiments, "Methods": page_methods}
st.sidebar.title("Credit Policy Lab")
choice = st.sidebar.radio("Navigate", list(PAGES))
st.sidebar.markdown("---")
st.sidebar.markdown("Causal ML portfolio project by **Sherry**.\n\n"
                    "Simulator calibrated to the UCI *Default of Credit Card Clients* panel (Yeh & Lien, 2009).")
if not need(ART / "policy_summary.json", ART / "policy_table.parquet"):
    PAGES[choice]()
