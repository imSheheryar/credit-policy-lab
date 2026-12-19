"""Regenerate the results tables from pipeline artifacts and inject them into the docs.

Every markdown table lives between ``<!-- tables:NAME -->`` and ``<!-- /tables:NAME -->`` markers.
Run after ``make all``:  python scripts/build_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DOCS = [ROOT / "README.md", ROOT / "reports" / "business_memo.md", ROOT / "reports" / "technical_report.md"]
LABELS = {
    "historical": "Historical logging policy",
    "heuristic_scorecard": "Scorecard heuristic",
    "greedy_uplift": "Greedy DR uplift",
    "dr_policy_tree": "DR policy tree (d=3)",
    "lp_constrained": "Constrained LP",
    "lp_guardrails": "LP + guardrails",
    "oracle_unconstrained": "Oracle (unconstrained)",
    "oracle_lp": "Oracle LP (feasible)",
}


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "|".join("---" for _ in header)
    out = ["| " + " | ".join(header) + " |", "|" + align + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def f(x: float, nd: int = 2, sign: bool = False) -> str:
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def causal_tables() -> dict[str, str]:
    c = json.loads((ART / "causal_metrics.json").read_text())
    pdm = c["pd_metrics"]["calibrated_test"]
    prop = c["propensity_metrics"]["ece_by_action"]
    te = c["truth_evaluation"]
    dml = c["linear_dml_spend"]
    ref = c["refutation"]
    model = md_table(["Metric", "Value"], [
        ["Default model (test) AUC / Gini", f"{f(pdm['auc'], 3)} / {f(pdm['gini'], 3)}"],
        ["Expected calibration error / Brier", f"{f(pdm['ece'], 4)} / {f(pdm['brier'], 4)}"],
        ["Propensity ECE: hold / CLI / promo", " / ".join(f(prop[k]["ece"], 4) for k in ("0", "1", "2"))],
        ["Share of test rows with genuine overlap (truth)", f"{te['true_overlap_share']:.1%}"],
        ["Share of score×utilisation cells whose truth was identified", f"{te['cell_truth_coverage']:.1%}"],
    ])
    spec = [("dr_profit_a1", "DR-Learner, CLI profit"), ("dr_profit_a2", "DR-Learner, promo profit"),
            ("dr_spend_a1", "DR-Learner, CLI spend"), ("cf_cli_profit", "Causal forest, CLI profit"),
            ("cf_cli_spend", "Causal forest, CLI spend"), ("cf_promo_profit", "Causal forest, promo profit")]
    rows = []
    for k, name in spec:
        d = te[k]
        cov = d.get("ci95_coverage_vs_cell_truth")
        rows.append([name, f(d["weighted_spearman"], 2), f(d["weighted_pehe"], 1), f(d["weighted_bias"], 2, True),
                     f"{100 * cov:.0f}%" if cov is not None else "n/a"])
    est = md_table(["Estimator (vs cell truth, overlap rows)", "Spearman", "wPEHE", "Bias", "CI coverage"], rows)
    a1, a2 = te["aipw_ate_profit_a1"], te["aipw_ate_profit_a2"]
    d1, d2 = dml["1"], dml["2"]
    ates = md_table(["Effect (NT$ per account-month)", "Naive contrast", "AIPW ATE [95% CI]", "Linear DML (spend)"], [
        ["Credit-limit increase",
         f"{te['naive_contrast_profit']['1']:.1f}",
         f"{a1['ate']:.2f} [{a1['ci'][0]:.2f}, {a1['ci'][1]:.2f}]",
         f"{d1.get('ate', float('nan')):.1f} [{d1.get('ci', [float('nan')])[0]:.0f}, {d1.get('ci', [float('nan'), float('nan')])[1]:.0f}]"],
        ["Promotional APR",
         f"{te['naive_contrast_profit']['2']:.1f}",
         f"{a2['ate']:.2f} [{a2['ci'][0]:.2f}, {a2['ci'][1]:.2f}]",
         f"{d2.get('ate', float('nan')):.1f} [{d2.get('ci', [float('nan')])[0]:.0f}, {d2.get('ci', [float('nan'), float('nan')])[1]:.0f}]"],
    ])
    rf = md_table(["Refutation", "Result", "Read"], [
        ["Placebo treatment (random)", f"{ref['placebo_ate_mean']:+.2f} NT$ [p5 {ref['placebo_ate_p05']:.2f}, p95 {ref['placebo_ate_p95']:.2f}]",
         "centred on zero -> no residual confounding signal"],
        ["Negative control outcome", f"{ref['negative_control_ate']:+.2f} NT$ [{ref['negative_control_ci'][0]:.1f}, {ref['negative_control_ci'][1]:.1f}]",
         "small vs main effect"],
        ["Dose / subset stability", f"mean ATE {ref['subset_ate_mean']:.1f} NT$ over {len(ref['subset_ates'])} random halves",
         "sign-stable across subsets" if min(ref["subset_ates"]) > 0 else "sign flips across subsets"],
        ["E-value, profit / default", f"{ref['e_value_profit']:.2f} / {ref['e_value_default']:.2f}",
         "unmeasured confounding >= that RR would explain the effect"],
    ])
    return {"causal_model": model, "causal_estimators": est, "causal_ates": ates, "causal_refutation": rf}


def policy_tables() -> dict[str, str]:
    s = json.loads((ART / "policy_summary.json").read_text())
    tab = pd.DataFrame(s["leaderboard"]).set_index("policy")
    rows = []
    for p, r in tab.iterrows():
        rows.append([LABELS[p], f(r["dr"], 2, True), f"[{r['dr_lo']:.2f}, {r['dr_hi']:.2f}]", f(r["true_value"], 2, True),
                     f(r["ope_error"], 2, True), f"{r['true_loss_rate']:.2%}", f"{r['share_cli']:.0%}", f"{r['share_promo']:.0%}"])
    lb = md_table(["Policy", "OPE (DR)", "95% CI", "True value", "OPE error", "90-day loss", "CLI share", "Promo share"], rows)
    rows = []
    for p in ["heuristic_scorecard", "greedy_uplift", "dr_policy_tree", "lp_constrained", "lp_guardrails"]:
        r = tab.loc[p]
        rows.append([LABELS[p], f(r["true_value"], 2, True), f(r["forced_value_incremental"], 2, True),
                     f(r["forced_total_profit_uplift_pct"] * 100, 1, True) + "%",
                     f(r["forced_ead_growth_pct"] * 100, 1, True) + "%",
                     f(r["forced_margin_per_1k_ead"], 1), f"{r['forced_loss_rate']:.2%}"])
    hist = tab.loc["historical"]
    interf = md_table(["Policy", "Truth (no interference)", "Forced rollout", "Portfolio profit", "Portfolio EAD",
                       "Margin (NT$/1k EAD)", "90-day loss"], rows)
    interf += (f"\n\nLogging policy for reference: forced rollout {hist['forced_value_incremental']:+.2f} NT$/account-month, "
               f"margin {hist['forced_margin_per_1k_ead']:.1f} NT$ per 1k EAD, 90-day loss {hist['forced_loss_rate']:.2%}. "
               "Forced rollout: the policy takes over from cycle 6 (after the training window and embargo), read on cycles 9-11, "
               "3 simulator seeds, paired against the logging policy.")
    rows = [[f"{r['loss_cap']:.1%}", "-", f(r["true_value"], 2, True), f"{r['true_loss_rate']:.2%}"]
            for _, r in pd.DataFrame(s["frontier"]).query("kind == 'loss-cap sweep'").iterrows()]
    rows += [["-", f"{r['promo_share']:.0%}", f(r["true_value"], 2, True), f"{r['share_promo']:.1%}"]
             for _, r in pd.DataFrame(s["frontier"]).query("kind == 'promo-budget sweep'").iterrows()]
    front = md_table(["Loss cap", "Promo budget", "True value (NT$/account-month)", "Realised loss / promo used"], rows)
    drift = md_table(["Decision cycle", "Max PSI", "Driver", "Status"], [
        [str(r["decision_month"]), f(r["max_psi"], 3), str(r["max_psi_feature"]), str(r["status"]).upper()] for r in s["drift"]])
    ab = md_table(["Abstain trigger", "Share of test rows"], [
        [k.replace("abstain_", "").replace("_", " "), f"{v:.1%}"] for k, v in s["abstain_rates"].items()])
    rows = [[f"`{r['rule']}`", r["action"], f"{r['share']:.1%}", f(r["dr_value_cli"], 2, True), f(r["dr_value_promo"], 2, True)]
            for r in s["policy_tree_rules"]]
    tree = md_table(["Leaf rule", "Action", "Share", "DR value CLI", "DR value promo"], rows)
    return {"leaderboard": lb, "interference": interf, "frontier": front, "drift": drift, "abstain": ab, "tree": tree}


def experiments_tables() -> dict[str, str]:
    e = json.loads((ART / "experiments.json").read_text())
    rows = [[r["estimator"], f"{r['var_reduction_pct']:.1f}%", f"{r['mde_at_10k_per_arm']:.1f}", f"{r['mde_at_100k_per_arm']:.1f}",
             f"{r['n_per_arm_for_3pct_lift']:,}"] for r in e["cuped"]["table"]]
    cuped = md_table(["Estimator", "Variance reduction", "MDE @10k/arm", "MDE @100k/arm", "Users/arm for 3% lift"], rows)
    names = {"clean": "Clean (sanity)", "sdk_drop": "SDK outage", "eligibility_filter": "Post-randomisation filter",
             "biased_hash": "Biased hash", "delayed_logging": "Delayed logging"}
    rows = [[names[k], f"{e['srm'][k]['treat_share']:.2%}", f"{e['srm'][k]['p_overall']:.1e}",
             "yes" if e["srm"][k]["srm_any_dimension"] else "no",
             "yes" if e["srm"][k]["metric_read_allowed"] else "**blocked**"] for k in names]
    srm = md_table(["Scenario", "Treated share", "SRM p-value", "Caught per segment", "Metric read"], rows)
    truth = e["switchback"]["truth"]
    dn = {"user_ab": "User-level A/B", "cluster_ab": "Household-cluster A/B", "switchback": "Switchback (naive)",
          "switchback_burnin": "Switchback + burn-in"}
    by = {r["design"]: r for r in e["switchback"]["summary"]}
    rows = [[dn[k], f"{by[k]['estimate_mean']:.2%}", f"{by[k]['bias_pct_of_truth']:+.0f}%", f"{by[k]['coverage']:.0%}",
             f"{by[k]['periods_used']:.0f}"] for k in dn if k in by]
    sw = md_table(["Design", "Mean estimate", "Bias vs truth", "CI coverage", "Periods used"], rows)
    sw += f"\n\nTrue full-rollout effect: {truth:.2%} of baseline spend."
    return {"cuped": cuped, "srm": srm, "switchback": sw}


def inject() -> None:
    tables = {**causal_tables(), **policy_tables(), **experiments_tables()}
    (ROOT / "reports" / "tables").mkdir(parents=True, exist_ok=True)
    for name, body in tables.items():
        (ROOT / "reports" / "tables" / f"{name}.md").write_text(body + "\n")
    for doc in DOCS:
        if not doc.exists():
            continue
        text = doc.read_text()
        for name, body in tables.items():
            start, end = f"<!-- tables:{name} -->", f"<!-- /tables:{name} -->"
            if start not in text:
                continue
            if end in text:
                pre, rest = text.split(start, 1)
                post = rest.split(end, 1)[1]
            else:  # unpaired marker: insert the table right after it and add the closing tag
                pre, post = text.split(start, 1)
            text = f"{pre}{start}\n{body}\n{end}{post}"
        doc.write_text(text)
        print("updated", doc.relative_to(ROOT))


if __name__ == "__main__":
    inject()
