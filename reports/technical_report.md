# Credit Policy Lab - Technical Report

*Causal decision-making for dynamic credit-limit and promotional-APR policy under risk, cannibalisation and interference.*

**Author:** Sherry · **Code:** `credit-policy-lab` · **Stack:** Python 3.12, dbt, DuckDB, LightGBM, EconML, SciPy, Streamlit

## 1. Problem statement

A credit-card issuer reviews each account every cycle and chooses one of three actions: `hold`, `credit-limit increase (CLI)` (+15% limit, persists for 6 months), or `promotional APR (promo)` (0% for 6 months on purchases, budget-limited to 12% of active accounts per cycle). The objective is to maximise **risk-adjusted portfolio profit** (interest and fee margin, net of expected loss) over 90-day windows, subject to:

* a **portfolio loss cap**: 90-day expected loss <= 2.2% of exposure (LGD 0.85),
* a **promo budget**: <= 12% of active accounts per cycle,
* an **underwriting capacity**: <= 30% of CLI applications granted per cycle (queue throttling above that),
* a **margin floor**: do not approve customers whose expected incremental margin is negative.

The decision must be **learned from observational logs** written by the bank's existing policy, **evaluated without an experiment**, and **protected against distribution shift**.

## 2. Data and simulator

### 2.1 Real data used for calibration

The UCI Taiwan credit-card dataset (Yeh & Lien, 2009): 30,000 clients, 23 features, 6 months of repayment history, 22.12% default rate. It calibrates the *marginal distributions* of default, full-payment share, utilisation, limits and spend (`configs/calibration.json`); the simulated utilisation median (0.254) matches the UCI median (0.250).

### 2.2 Simulator

`credit_policy_lab.simulator` is a vectorised NumPy engine: 40,000 synthetic accounts x 12 monthly snapshots, decision cycles 2-11, logging 389k decision rows in ~6 s. Each account carries latent risk (bureau score, PD), limit, balance, spend, payment behaviour, promo state, household membership (8% are members of 2-person households sharing a spending budget) and tenure. The data-generating process includes:

| Channel | Mechanism |
|---|---|
| CLI | +15% limit; raises exposure (EAD) and enables more spend for credit-hungry accounts; margin per EAD declines; PD unchanged short-term, utilisation-driven PD next cycle |
| Promo | +45% spend for eligible (not promo-active) customers; +8% for mid-utilisation revolvers but *cannibalises* pay-down (lower interest); 6-month duration |
| Spillover | treated household members divert ~part of the partner's spend (cannibalisation) |
| Capacity | grants throttled when CLI volume > 30% of applications; congestion dilutes realised effect |
| Path effects | CLIs compound over cycles (limit stack); promos persist 6 months |
| Drift | cycle 10: bureau score -45, utilisation +0.08 |

The **logging policy** mimics a real bank: high scores and low utilisation attract CLIs; mid-utilisation revolvers receive promos; risky accounts receive nothing. It is deliberately suboptimal (promos to revolvers), creating confounding.

### 2.3 Ground truth

`run_truth_grid` runs a Monte-Carlo grid of 12 (bureau-score decile x utilisation bucket) cells x 3 actions x 10k replications with fixed contexts, yielding the **cell-level true ATE** and CATE. Truth is identified only where the cell has overlap in the logged data (75.5% of test rows); out-of-overlap rows are excluded from estimator scoring. This is the only way to score causal estimators without an experiment and it is used **exclusively for evaluation**.

## 3. Feature engineering and point-in-time correctness

The DuckDB warehouse is built by dbt:

* `stg_*`: typed snapshots, decisions, and outcomes with key tests (`unique`, `not_null`, `relationships`).
* `features_account_month`: point-in-time features computed **only from data strictly before** the decision month: rolling spend and utilisation (3m), payment ratio (3m), max/count delinquency (6m), promo months (6m), score change (3m), CLI count (12m).

Correctness guarantees:

1. `tests/test_leakage.py` fails if any outcome column (e.g. `default_90d`, `spend_next`, `true_tau_*`) appears in `MODEL_FEATURES`.
2. `tests/test_feature_parity.py` checks that the dbt SQL features and the vectorised **online runtime features** (`features/runtime.py`, used by the live `AllocationPolicy`) agree row by row (training-serving skew).
3. An **embargo** of cycles 6-8: the decision months whose 90-day outcomes overlap the test window are never used for fitting.

## 4. Causal layer

### 4.1 Nuisance models

* **PD model:** LightGBM binary classifier (binary_logloss, early stopping), isotonic calibration on the embargo window.
* **Propensities:** multinomial LightGBM over {hold, CLI, promo}, calibrated per action.
* **Outcome models:** per-action LightGBM regressors for risk-adjusted profit and spend, cross-fitted (5 folds).

### 4.2 Effect estimators

* **AIPW ATE:** `psi = mu1 - mu0 + e-weighted residuals`, with influence-function SEs.
* **DR-Learner CATE:** cross-fitted pseudo-outcomes `psi_i(a) = mu_a(x) - mu_0(x) + (1{a_i=a}/e_a(x) - 1{a_i=0}/e_0(x)) (y_i - mu_{a_i}(x))`, winsorised at the 1st/99th percentiles, then regressed on features. Intervals from cross-fitted standard errors.
* **Causal forest** (`econml` `CausalForestDML` / GRF) with pointwise intervals.
* **LinearDML** on spend.

### 4.3 Results

<!-- tables:causal_model -->
| Metric | Value |
|---|---|
| Default model (test) AUC / Gini | 0.857 / 0.714 |
| Expected calibration error / Brier | 0.0081 / 0.0146 |
| Propensity ECE: hold / CLI / promo | 0.0068 / 0.0061 / 0.0053 |
| Share of test rows with genuine overlap (truth) | 75.5% |
| Share of score×utilisation cells whose truth was identified | 99.4% |
<!-- /tables:causal_model -->

<!-- tables:causal_estimators -->
| Estimator (vs cell truth, overlap rows) | Spearman | wPEHE | Bias | CI coverage |
|---|---|---|---|---|
| DR-Learner, CLI profit | 0.25 | 29.3 | +2.35 | n/a |
| DR-Learner, promo profit | 0.12 | 29.1 | +0.66 | n/a |
| DR-Learner, CLI spend | 0.38 | 226.9 | +9.75 | n/a |
| Causal forest, CLI profit | 0.48 | 5.8 | +4.10 | 25% |
| Causal forest, CLI spend | 0.66 | 118.8 | +11.01 | 45% |
| Causal forest, promo profit | 0.21 | 16.1 | +3.13 | 22% |
<!-- /tables:causal_estimators -->

<!-- tables:causal_ates -->
| Effect (NT$ per account-month) | Naive contrast | AIPW ATE [95% CI] | Linear DML (spend) |
|---|---|---|---|
| Credit-limit increase | 47.6 | 7.77 [6.95, 8.58] | 95.9 [-347, 539] |
| Promotional APR | 12.5 | -12.35 [-15.39, -9.30] | -205.4 [-688, 277] |
<!-- /tables:causal_ates -->

**Interpretation.** The naive difference in means overstates the CLI effect by ~6x (confounding by score: CLIs go to good customers who are profitable anyway). AIPW and DR-Learner agree on the sign and magnitude of the ATE. Heterogeneity matters: the **average** promo effect is strongly negative (-12.3 NT$), and the causal forest identifies the sub-population where promos work (inactive promo, high payment ratio).

The DR-Learner's ranking of CLI profit is modest (Spearman ~0.2) because profit has heavy tails; the causal forest ranks better but its intervals under-cover (nominal 95%, empirical 22-25% against cell truth). Both facts are documented rather than hidden, and they motivate the pessimistic (LCB) guardrail policy and the explicit abstain rate.

### 4.4 Refutations and sensitivity

<!-- tables:causal_refutation -->
| Refutation | Result | Read |
|---|---|---|
| Placebo treatment (random) | +0.03 NT$ [p5 -1.00, p95 0.56] | centred on zero -> no residual confounding signal |
| Negative control outcome | -2.66 NT$ [-12.8, 7.5] | small vs main effect |
| Dose / subset stability | mean ATE 10.0 NT$ over 10 random halves | sign-stable across subsets |
| E-value, profit / default | 1.41 / 1.85 | unmeasured confounding >= that RR would explain the effect |
<!-- /tables:causal_refutation -->

The placebo treatment gives an effect centred on zero (p5-p95 straddles 0), which means the estimator does not find an effect where none exists. E-values: unmeasured confounding would need to be associated with treatment and outcome by a risk ratio of at least ~1.4-1.8 to explain away the CLI effect, a modest bar; hence the honest framing ("direction credible, magnitude to be re-estimated on real data").

## 5. Policy learning

### 5.1 Candidate policies

| Policy | Definition |
|---|---|
| `historical` | logging policy |
| `heuristic_scorecard` | scorecard rules: CLI if score >= 690, util <= 0.35, no DPD, spend/limit >= 0.08; promo if score >= 720, util <= 0.12, tenure >= 24m, no DPD |
| `greedy_uplift` | arg-max DR-Learner profit CATE (naive causal ML) |
| `dr_policy_tree` | depth-3 tree on DR scores (max profit per leaf) |
| `lp_constrained` | LP on expected profit with loss cap, promo budget, capacity and margin floor |
| `lp_guardrails` | LP on pessimistic CATE LCB with abstain masks and drift freeze |
| `oracle_unconstrained` / `oracle_lp` | arg-max of **true** CATE, with and without constraints |

### 5.2 Interpretable DR policy tree

The tree recursively splits on the feature with the best doubly-robust profit gain, with a minimum leaf of 2,500 rows and depth 3. Leaves prescribe one action each:

<!-- tables:tree -->
| Leaf rule | Action | Share | DR value CLI | DR value promo |
|---|---|---|---|---|
| `util_3m_avg <= 0.0175 AND bureau_score <= 522` | cli_plus_15pct | 1.9% | +6.93 | -10.78 |
| `util_3m_avg <= 0.0175 AND bureau_score > 522 AND log_credit_limit <= 8.05` | cli_plus_15pct | 2.7% | +0.44 | -2.00 |
| `util_3m_avg <= 0.0175 AND bureau_score > 522 AND log_credit_limit > 8.05` | promo_apr_6m | 6.5% | +2.29 | +18.09 |
| `util_3m_avg > 0.0175 AND promo_active <= 0 AND pay_ratio_3m <= 0.768` | cli_plus_15pct | 77.9% | +9.22 | -18.33 |
| `util_3m_avg > 0.0175 AND promo_active <= 0 AND pay_ratio_3m > 0.768` | promo_apr_6m | 4.1% | +6.74 | +13.46 |
| `util_3m_avg > 0.0175 AND promo_active > 0 AND log_credit_limit <= 7.93` | cli_plus_15pct | 2.9% | +0.03 | -3.70 |
| `util_3m_avg > 0.0175 AND promo_active > 0 AND log_credit_limit > 7.93` | promo_apr_6m | 4.1% | +0.37 | +14.10 |
<!-- /tables:tree -->

### 5.3 Constrained optimisation

For each account `i` and action `a`, let `tau_ia` be the estimated incremental profit and `d_ia` the incremental 90-day expected loss. Solve:

```
maximise   sum_i sum_a pi_ia tau_ia
s.t.       sum_i pi_ia = 1 for all i                       (one action per account)
           sum_i sum_a pi_ia d_ia <= loss_cap * sum_i EAD_i   (portfolio loss cap)
           sum_i pi_i,promo <= promo_share * n                (promo budget)
           sum_i pi_i,cli <= capacity * n                     (underwriting capacity)
           pi_ia = 0 if tau_ia < margin_floor                 (margin floor)
           pi_ia in {0, 1}
```

The LP is solved as a linear relaxation and rounded per account to the arg-max of the LP solution; the constraint slacks are reported. The **guardrail** variant uses `tau_ia` at its 95% lower confidence bound (pessimistic) and restricts to accounts passing the overlap, PD and drift masks. The **frontier** sweeps the loss cap and the promo budget, reporting the LP objective and the **true** value at each point.

<!-- tables:frontier -->
| Loss cap | Promo budget | True value (NT$/account-month) | Realised loss / promo used |
|---|---|---|---|
| 1.8% | - | +2.12 | 0.45% |
| 2.0% | - | +2.34 | 0.45% |
| 2.2% | - | +2.56 | 0.45% |
| 2.4% | - | +2.67 | 0.45% |
| 2.6% | - | +2.67 | 0.45% |
| - | 6% | +2.39 | 6.0% |
| - | 8% | +2.50 | 7.8% |
| - | 10% | +2.54 | 8.8% |
| - | 12% | +2.56 | 9.4% |
| - | 16% | +2.57 | 10.0% |
<!-- /tables:frontier -->

### 5.4 Guardrails

* **Overlap:** propensity of the action above a minimum.
* **Pessimistic effect:** LCB of the DR-Learner CATE > 0.
* **Risk ceiling:** PD above a maximum.
* **Drift freeze:** if PSI of key inputs vs the rolling reference exceeds 0.2 for any feature, the whole cycle falls back to hold.

<!-- tables:drift -->
| Decision cycle | Max PSI | Driver | Status |
|---|---|---|---|
| 9 | 0.019 | utilization | OK |
| 10 | 1.478 | utilization | ALERT |
| 11 | 0.035 | utilization | OK |
<!-- /tables:drift -->

<!-- tables:abstain -->
| Abstain trigger | Share of test rows |
|---|---|
| risk pd | 3.0% |
| drift | 33.3% |
| overlap cli | 23.5% |
| cate ci cli | 72.0% |
| overlap promo | 24.9% |
| cate ci promo | 88.3% |
<!-- /tables:abstain -->

## 6. Off-policy evaluation

The DR estimator relative to a baseline policy `pi_0` (hold):

```
V(pi) - V(pi_0) = (1/n) sum_i sum_a [ (pi_ia - pi0_ia) mu_ia + (pi_ia - pi0_ia)/e_ia * (y_i - mu_{a_i}) ]
```

Confidence intervals come from a stratified bootstrap over decision months (1,000 reps). The **effective sample size** is reported as a reliability diagnostic; the drift-freeze policy loses test rows in cycle 10, which is why its n_eff is lower.

### 6.1 Leaderboard

<!-- tables:leaderboard -->
| Policy | OPE (DR) | 95% CI | True value | OPE error | 90-day loss | CLI share | Promo share |
|---|---|---|---|---|---|---|---|
| Historical logging policy | +0.90 | [0.38, 1.43] | +0.62 | +0.28 | 0.39% | 22% | 5% |
| Scorecard heuristic | +1.64 | [0.96, 2.46] | +1.29 | +0.35 | 0.38% | 14% | 2% |
| Greedy DR uplift | +9.22 | [8.41, 10.22] | +2.80 | +6.42 | 0.46% | 33% | 14% |
| DR policy tree (d=3) | +4.57 | [3.36, 5.90] | +2.02 | +2.55 | 0.53% | 69% | 31% |
| Constrained LP | +8.94 | [8.21, 9.71] | +2.56 | +6.37 | 0.45% | 19% | 9% |
| LP + guardrails | +2.94 | [2.40, 3.51] | +2.05 | +0.89 | 0.40% | 9% | 5% |
| Oracle (unconstrained) | +5.48 | [4.58, 6.46] | +6.06 | -0.58 | 0.41% | 50% | 19% |
| Oracle LP (feasible) | +3.29 | [2.56, 4.11] | +5.36 | -2.07 | 0.40% | 18% | 12% |
<!-- /tables:leaderboard -->

![Policy leaderboard](figures/10_policy_leaderboard.png)

**Key observation - optimizer's curse.** Policies that were *arg-maxed over the same model* used for evaluation (`greedy_uplift`, `lp_constrained`) have OPE errors of **+6.4 NT$**, roughly 3x their true value. The tree and the LCB-guardrail LP, which shrink the estimator (depth, pessimistic bounds), are much less biased (0.9-2.6 NT$). This is why the recommendation is LP + guardrails, and why production decisions should never be evaluated by the model that made them.

## 7. Interference and path effects

A single-step OPE estimate is the value of a policy that is applied once, without state change. In reality, CLIs persist (limit stacking), promos last 6 months, throttling depends on aggregate volume, and household members cannibalise each other. The **forced rollout** replaces the logging policy from cycle 6 with the candidate policy and runs the full portfolio for the remaining cycles, using identical seeds for each policy (paired differences). All metrics are computed on the test cycles 9-11:

<!-- tables:interference -->
| Policy | Truth (no interference) | Forced rollout | Portfolio profit | Portfolio EAD | Margin (NT$/1k EAD) | 90-day loss |
|---|---|---|---|---|---|---|
| Scorecard heuristic | +1.29 | +4.40 | +15.1% | -5.3% | 14.9 | 0.41% |
| Greedy DR uplift | +2.80 | -1.35 | -4.7% | +6.2% | 11.0 | 0.53% |
| DR policy tree (d=3) | +2.02 | -4.03 | -13.9% | -2.3% | 10.8 | 0.54% |
| Constrained LP | +2.56 | +0.49 | +1.6% | +35.2% | 9.2 | 0.52% |
| LP + guardrails | +2.05 | +0.64 | +2.2% | +4.5% | 12.0 | 0.41% |

Logging policy for reference: forced rollout +0.00 NT$/account-month, margin 12.3 NT$ per 1k EAD, 90-day loss 0.41%. Forced rollout: the policy takes over from cycle 6 (after the training window and embargo), read on cycles 9-11, 3 simulator seeds, paired against the logging policy.
<!-- /tables:interference -->

![Interference](figures/13_interference.png)

Three effects emerge. (1) **Repeated CLIs compound exposure**: the unconstrained LP issues CLIs to 19% of accounts every cycle; granted limits stack, and portfolio EAD grows **35%** while margin per unit of EAD falls from 12.3 to 9.2 NT$. (2) **Capacity congestion**: the DR tree and greedy policies prescribe CLIs to 69% and 33% of accounts, more than twice the 30% underwriting capacity, so realised grant probabilities and effects are diluted - and the tree, second-best in single-step OPE, loses money. (3) **Persistent promos cannibalise later cycles**: the logging policy's promos to revolvers depress both profit and spend, and the conservative scorecard, which stops them, earns 15% more portfolio profit with 5% less exposure.

**Ranking reversal.** The single-step OPE ranking (greedy > LP > tree > LP + guardrails > heuristic > logging) does not match the rollout ranking (heuristic > LP + guardrails > logging > greedy > tree). OPE is unbiased for the quantity it estimates - the value of applying each policy once to the logged state distribution - but that quantity is not the value of running the policy repeatedly. Evaluating dynamic policies requires either dynamic evaluation (as here) or explicit modelling of the state transitions (e.g. an MDP over the limit state).

## 8. Experimentation science

### 8.1 CUPED and ML-CUPED

On the re-randomised RCT (pre-period spend as the covariate; theta by regression on the control arm; cross-fitted LightGBM for ML-CUPED):

<!-- tables:cuped -->
| Estimator | Variance reduction | MDE @10k/arm | MDE @100k/arm | Users/arm for 3% lift |
|---|---|---|---|---|
| Raw difference-in-means | 0.0% | 111.5 | 35.3 | 77,057 |
| CUPED (3-month spend) | 81.8% | 47.6 | 15.0 | 14,023 |
| ML-CUPED (10 pre-period features) | 80.7% | 49.0 | 15.5 | 14,902 |
<!-- /tables:cuped -->

<!-- tables:srm -->
| Scenario | Treated share | SRM p-value | Caught per segment | Metric read |
|---|---|---|---|---|
| Clean (sanity) | 50.03% | 8.5e-01 | no | yes |
| SDK outage | 48.34% | 0.0e+00 | yes | **blocked** |
| Post-randomisation filter | 48.67% | 1.1e-16 | yes | **blocked** |
| Biased hash | 48.64% | 0.0e+00 | yes | **blocked** |
| Delayed logging | 49.05% | 2.8e-09 | yes | **blocked** |
<!-- /tables:srm -->

### 8.2 Switchback vs user-level A/B

Monte-Carlo of 200 replications, cohort of 6,000 units, 8 periods, heterogeneity (lognormal sd 0.35), household spillover (20% of the partner's effect), capacity 35%, carryover decay 0.5, common period shocks. The estimand is the **full-rollout** effect (all eligible treated, capacity congestion applied), estimated analytically. The designs:

* **User-level A/B:** Bernoulli(0.5) every period. Over-reports because control users are partly cannibalised by their treated household partners and because 50% treated enjoys much higher grant probability than 100% rollout.
* **Household-cluster A/B:** removes the direct partner contamination but still ignores rollout congestion.
* **Switchback (naive):** alternate whole-portfolio on/off periods; inference by period-level differences. Under-reports because carryover keeps control periods partly treated.
* **Switchback + burn-in:** two-period blocks, the first period after each switch discarded. Removes most carryover bias, but leaves only 2 usable pairs -> wide CIs, low coverage.

<!-- tables:switchback -->
| Design | Mean estimate | Bias vs truth | CI coverage | Periods used |
|---|---|---|---|---|
| User-level A/B | 2.37% | +46% | 22% | 8 |
| Household-cluster A/B | 3.25% | +100% | 0% | 8 |
| Switchback (naive) | 0.75% | -54% | 86% | 4 |
| Switchback + burn-in | 1.08% | -34% | 70% | 2 |

True full-rollout effect: 1.63% of baseline spend.
<!-- /tables:switchback -->

## 9. Engineering

| Concern | Implementation |
|---|---|
| Reproducibility | single seeded `Config` (YAML), typed dataclass access, all pipelines deterministic given the seed |
| Resume | causal pipeline checkpoints heavy models (`artifacts/_causal_ctx.joblib`) |
| Tests | simulator invariants, leakage, dbt-vs-runtime feature parity, policy layer (OPE baseline, confounding regression, rolling drift) |
| CI | ruff, mypy (non-blocking), pytest with coverage on Python 3.11/3.12 |
| Dashboard | `export_dashboard` copies a slim bundle to `artifacts/dashboard/`, committed so the app runs from a fresh clone |
| Tables | `scripts/build_tables.py` regenerates every table in README, memo and report from artifacts |

## 10. Limitations and next steps

1. **Simulator realism.** Calibrated marginals, but no real long-tail credit losses, macro cycles or fraud. The ground-truth framework is the contribution; the magnitudes need re-estimation on production data.
2. **DR-Learner ranking.** Improving it (e.g. X-learner, or fitting the policy directly on pseudo-outcomes, as in the DR tree) is the next modelling step; the LP currently uses a weak ranker protected by pessimism.
3. **Dynamic policy.** The LP is myopic: it ignores limit stacking and future state, which is exactly why its single-step ranking does not survive the rollout. A long-horizon formulation (MDP / RL over the limit state, or model-predictive control over 6 months) is the natural extension; until then, pessimistic, low-volume policies and explicit limit-stack caps are the safe operating point.
4. **Interference-aware OPE.** Single-step OPE cannot see capacity throttling; an estimator that models the global constraint (e.g. clipping the realised policy share) would reduce the gap documented in section 7.
