# Credit Policy Lab: Project Plan

**Dynamic Credit-Limit & Promotional APR Policy Under Risk, Cannibalization, and Spillover**

This is the plan I would follow to turn the brief into an advanced, recruiter-facing portfolio project. It keeps every element of the original scope and adds what separates a strong candidate from an average one: real-data grounding, ground-truth validation, production engineering, interpretable business output, and a recruiter-facing story.

---

## 1. What the brief asks for (summary)

At each monthly billing cycle, decide per active cardholder between `hold_limit`, `cli_plus_15pct`, or `promo_apr_6m`, subject to a portfolio expected-loss cap (2.2%), a promo budget cap (12% of active accounts per cycle), and a per-account margin floor. Deliverables include a point-in-time feature contract with leakage tests, nuisance models with calibration diagnostics, DML vs. Causal Forest / DR-Learner CATE estimation, IPW vs. SNIS off-policy evaluation with effective sample size and bootstrap CIs, a constrained optimizer with an abstain rule, and an experimentation lab covering SRM detection, CUPED, and switchback / cluster interference.

---

## 2. How I will make it better

**1. Ground truth you can measure against.** A simulator has a known data-generating process, so I will store the true potential outcomes for all three actions for every account-month. That lets us report estimator bias, CATE recovery, and **policy regret versus an oracle** (the best policy that knows the truth and respects the same constraints). Most portfolio projects can only say "this looks reasonable"; this one can say "our policy captures 91% of the oracle's profit and beats the historical logging policy by $X."

**2. Calibrated to a real credit dataset.** Use the UCI "Default of Credit Card Clients" Taiwan dataset (30,000 cardholders with 6 months of billing, payment, and utilization history). Its monthly panel is ideal for building genuine point-in-time features. The simulator inherits its limit, utilization, delinquency, and default-rate distributions, plus a documented causal graph (DAG) rather than arbitrary magic numbers.

**3. A real data contract, not just "SQL-style."** Implement the feature layer as a **dbt project on DuckDB**, with as-of (point-in-time) joins, 90-day outcome embargo splits, and dbt tests for uniqueness and freshness. Add **pytest leakage assertions**: a regression test that deliberately perturbs future data and proves feature values do not change.

**4. Production-grade ML engineering.** A typed Python package (`src/credit_policy_lab/`), YAML-config-driven experiments, fixed seeds, a Makefile with one-command reproduction, `ruff` + `mypy`, `pytest` with coverage, a GitHub Actions CI workflow, structured experiment logs, and SHAP explanations for the risk model.

**5. A richer causal stack.** Cross-fitted LightGBM nuisances; multi-action DR-Learner and Causal Forest (EconML); isotonic recalibration of the default model; Brier, ECE, KS, and Gini; and refutation checks (placebo treatment, negative-control outcome, subset refutation) plus an E-value sensitivity analysis. These answer "how do you know your effect estimates aren't an artifact?"

**6. Stronger off-policy evaluation.** IPW, self-normalized SNIS, and doubly-robust (DR) estimators side by side, with weight clipping/trimming, effective sample size (N_eff), overlap plots, and stratified bootstrap CIs. I will show where SNIS and DR reduce variance relative to plain IPW.

**7. Business-ready policy layer.** An interpretable depth-2 policy tree (the rules a credit team can actually approve), plus an LP allocation that maximizes expected incremental profit under the loss cap, promo budget, and margin floor. Allocations use pessimistic (lower-confidence-bound) uplifts. Outputs include an efficient frontier (profit vs. loss cap), a **policy leaderboard** (historical policy, scorecard heuristic, greedy uplift, constrained LP), and explicit abstain rules triggered by poor overlap, CATE CIs crossing zero, risk-threshold breaches, or **PSI drift detection** between training and scoring snapshots.

**8. An experimentation lab that teaches the lesson.** A/B test simulator with injected SRM bugs (SDK logging drop, eligibility filter mismatch, biased hashing, delayed logging) and chi-square plus per-dimension guards that block metric reads. CUPED with the pre-period covariate θ = Cov(Y, X_pre) / Var(X_pre), extended to **ML-CUPED** (an ML model of pre-period behavior as the control variate), quantifying MDE and sample-size reduction. A switchback simulator with carryover decay and household-level cluster randomization, quantifying how much naive user-level A/B tests over- or under-state true policy value.

**9. Recruiter-facing artifacts.** A README that tells the business story with architecture diagram and headline results; a business memo for a VP of Credit; a technical report (Markdown + PDF); a policy leaderboard chart; and an interactive **Streamlit "Credit Policy Lab" dashboard** where a recruiter can move the loss cap and promo budget sliders and watch the recommended policy, expected profit, and risk change live.

---

## 3. Architecture

```
UCI credit panel ──► Simulator (DGP + logging policy + interference) ──► Raw tables (DuckDB)
                                                                              │
                                          dbt models: staging ► as-of snapshots ► PIT features ► train/val/embargo splits
                                                                              │
                     ┌──────────────────────────┼──────────────────────────────┐
                     ▼                          ▼                              ▼
            Nuisance models            CATE estimators              Experimentation lab
      (spend, PD, propensity;     (DR-Learner, Causal Forest,     (SRM injection, CUPED /
       calibration, SHAP)           DML for continuous lift)        ML-CUPED, switchback,
                     │                          │                   cluster randomization)
                     └──────────────┬───────────┘                              │
                                    ▼                                          ▼
                      OPE (IPW / SNIS / DR, N_eff, bootstrap CI) ◄── interference bias study
                                    │
                                    ▼
            Constrained optimizer (LP + policy tree) + abstain / drift guardrails
                                    │
                                    ▼
          Policy leaderboard ► business memo ► Streamlit dashboard ► README
```

---

## 4. Simulator design (semi-synthetic structural model)

- **Population:** ~60k accounts × 12 monthly cycles, bootstrapped and calibrated from the UCI panel (limits, utilization, delinquency, default rate), with a FICO-like bureau score, tenure, and credit limit.
- **Latent segments:** pay-in-full transactors, profitable revolvers, credit-hungry fragile users, opportunistic abusers, and household-shared-budget users. Treatment effects differ by segment and by observed utilization/tenure/score, producing both positive and negative uplift.
- **Effects:** CLI on spend, revolving balance, and 90-day PD (logit shift); promo APR on spend timing, balance retention (cannibalization of interest income), and PD.
- **Interference:** a per-cycle underwriting capacity cap (excess approvals queue and expire), shared household promo budgets (displacement of spend), and fraud-queue congestion (fraud losses scale with CLI volume).
- **Logging policy:** propensity tied to bureau score, utilization, and tenure, deliberately creating the overlap/positivity traps described in the brief.
- **Profit model:** interchange + net interest − funding cost − expected charge-off (PD × balance × LGD) − promo cost, with a per-account margin floor.

---

## 5. Execution phases

| Phase | Work | Key output |
|---|---|---|
| 0 | Repo scaffold, config, CI, Makefile | Installable package, green CI |
| 1 | Download UCI data, EDA + calibration analysis | Data report, distribution figures |
| 2 | Structural simulator with ground-truth potential outcomes | Simulator, DGP docs, DAG, tests |
| 3 | dbt/DuckDB point-in-time features + embargo splits | dbt project, leakage pytest suite |
| 4 | Nuisance models + calibration + SHAP | Calibration report (Brier, ECE, KS, Gini) |
| 5 | CATE: DR-Learner, Causal Forest, DML + refutations | CATE recovery figures vs. truth |
| 6 | OPE: IPW / SNIS / DR, N_eff, bootstrap CIs | OPE comparison table |
| 7 | Constrained LP + policy tree + abstain + PSI drift | Policy rules, frontier, leaderboard |
| 8 | SRM, CUPED / ML-CUPED, switchback / cluster lab | MDE tables, bias-vs-truth figures |
| 9 | Streamlit dashboard | Interactive policy simulator |
| 10 | Business memo, technical report, README, diagrams | Final portfolio package |

---

## 6. Tech stack

Python 3.11+, pandas/polars, scikit-learn, LightGBM, EconML, statsmodels, SHAP, DuckDB, dbt-duckdb, matplotlib/seaborn/plotly, Streamlit, pytest, ruff, mypy, GitHub Actions.

---

## 7. Default decisions (changeable)

- Dataset: UCI Taiwan credit-card default panel (direct, no login required). Give Me Some Credit would require a Kaggle login.
- Report language: English (recruiter-facing).
- Delivery: a complete GitHub-ready repository, zipped, plus the report, business memo, figures, and dashboard. No GitHub push unless you provide a repository.
- The dashboard is included; it can be dropped if you prefer a lighter package.
