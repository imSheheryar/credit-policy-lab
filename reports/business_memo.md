# Business memo: next-generation credit-limit and promo-APR decisioning

**To:** VP of Credit, Card Products
**From:** Data Science - Credit Policy
**Subject:** What we learned from the Credit Policy Lab, and the three changes we recommend
**Status:** Internal draft for discussion

## Executive summary

We built a causal decision system that decides, every cycle, whether each account should get a **credit-limit increase (CLI)**, a **promotional APR (promo)**, or **no action**. It was developed and stress-tested on a simulator calibrated to our real portfolio statistics, which lets us score every method against the true answer. The system produces an **interpretable policy tree** for the credit team, a **constrained optimiser** that respects our loss cap, promo budget and underwriting capacity, and **guardrails** that tell the model when not to act.

Three findings matter for the business:

1. **Today's promo targeting is value-destructive.** The average effect of a promo on a mid-utilisation revolver is **-12.3 NT$ per account-month** (95% CI [-15.4, -9.3]). Those customers pay down earlier and cannibalise the interest we would have earned. Promo should be a targeted acquisition / reactivation tool, not a default lever for revolvers.
2. **A budget-aware policy beats rules by ~60% on paper - but the portfolio test changes the ranking.** In single-step off-policy evaluation, the LP + guardrail policy and the DR policy tree earn **2.05-2.02 NT$ per account-month vs 1.29 NT$ for a hand-written scorecard**. When each policy actually runs the portfolio for six cycles, the DR tree **loses 4.0 NT$ per account-month (-13.9% portfolio profit)** - it over-issues CLIs beyond underwriting capacity - while the conservative scorecard **earns +4.4 NT$ (+15% profit) with 5% less exposure**. LP + guardrails stays positive (+0.64 NT$).
3. **User-level A/B tests overstate the value of rollout decisions.** With underwriting capacity and household spillover, a user-level test reports about **+46%** more spend lift than a full rollout delivers, and a household-cluster test about **+100%**. Decisions on capacity-constrained actions should be validated with portfolio-level or switchback designs, not user-level A/B.

## Recommendation 1 - Re-target promo away from revolvers

<!-- tables:causal_ates -->
| Effect (NT$ per account-month) | Naive contrast | AIPW ATE [95% CI] | Linear DML (spend) |
|---|---|---|---|
| Credit-limit increase | 47.6 | 7.77 [6.95, 8.58] | 95.9 [-347, 539] |
| Promotional APR | 12.5 | -12.35 [-15.39, -9.30] | -205.4 [-688, 277] |
<!-- /tables:causal_ates -->

The naive comparison (+12.5 NT$) makes promos look positive. Once we correct for *who* already gets promos, the effect on profit is negative. The optimiser stops sending promos to revolvers automatically and spends the promo budget on customers with inactive promos and high payment ratios, where it works.

**Action:** review the current promo eligibility logic with Card Product; run a 4-week holdout on the "promo to revolver" population before removing it.

## Recommendation 2 - Launch a challenger policy behind guardrails

![Policy leaderboard](figures/10_policy_leaderboard.png)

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

The most reliable single-step estimate belongs to **LP + guardrails**: pessimistic (lower-confidence-bound) effects, abstain rules for out-of-overlap or uncertain customers, and a drift freeze when input distributions move. Its off-policy estimate (+2.94 NT$) is **within 0.9 NT$ of the true single-step value (+2.05)**. Aggressive policies (greedy uplift, unconstrained LP) look much better on paper (+9 NT$) but are badly overstated: they were arg-maxed over the same model used to evaluate them.

The portfolio rollout adds the decisive lesson: **the scorecard beats every ML policy over six cycles** because it is conservative - CLIs only to good, low-utilisation customers within underwriting capacity, promos almost never. The ML policies over-issue actions that persist for months.

The interpretable tree gives the credit team the same logic in readable rules (e.g. *low utilisation + weak bureau score -> CLI*; *high utilisation + inactive promo + high payment ratio -> promo*).

![Interference: user-level view vs portfolio view](figures/13_interference.png)

**Action:** launch the conservative scorecard logic as the first 10% challenger (it is explainable and wins the portfolio test), with LP + guardrails as the second challenger once limit-stacking rules are in place. Size the expected effect with the portfolio rollout, not the A/B or single-step estimate. Never approve a policy on its own single-step evaluation.

## Recommendation 3 - Upgrade our experiment platform

<!-- tables:cuped -->
| Estimator | Variance reduction | MDE @10k/arm | MDE @100k/arm | Users/arm for 3% lift |
|---|---|---|---|---|
| Raw difference-in-means | 0.0% | 111.5 | 35.3 | 77,057 |
| CUPED (3-month spend) | 81.8% | 47.6 | 15.0 | 14,023 |
| ML-CUPED (10 pre-period features) | 80.7% | 49.0 | 15.5 | 14,902 |
<!-- /tables:cuped -->

* **CUPED** on a single 3-month spend covariate cuts variance by **~82%**. For the same power, the bank needs **77k -> 14k users per arm** (for a 3% spend lift). That is roughly 5x more experiments per year at the same traffic.
* **SRM guards** catch five realistic failures (SDK outage, post-randomisation filter, biased hash, delayed logging) that would otherwise silently produce wrong decisions. In our test, a biased hash looked fine in aggregate but failed on the "Android" segment.
* **Switchback** designs are needed for capacity-constrained actions; with few cycles their CIs are wide, so we should plan for longer cycles rather than reading early.

**Action:** adopt CUPED by default, SRM checks as a release gate, and portfolio/switchback designs for any decision that is capacity-constrained.

## Risks and what we do not know

* The analysis uses a **simulator**, not production data. The direction of effects is credible (it matches known industry cannibalisation patterns) but magnitudes must be re-estimated on our data.
* Single-step evaluation **cannot see limit compounding**: repeated CLIs grow exposure over time. We recommend explicit limits on stacked CLIs (e.g. max one CLI every 6 months) until a dynamic policy is evaluated on real panel data.
* Drift in score distributions (a -45 point shock in our simulation) can invalidate the policy within one cycle; the freeze guard is mandatory.

## Appendix: efficient frontier and drift monitor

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

<!-- tables:drift -->
| Decision cycle | Max PSI | Driver | Status |
|---|---|---|---|
| 9 | 0.019 | utilization | OK |
| 10 | 1.478 | utilization | ALERT |
| 11 | 0.035 | utilization | OK |
<!-- /tables:drift -->
