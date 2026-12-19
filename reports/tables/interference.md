| Policy | Truth (no interference) | Forced rollout | Portfolio profit | Portfolio EAD | Margin (NT$/1k EAD) | 90-day loss |
|---|---|---|---|---|---|---|
| Scorecard heuristic | +1.29 | +4.40 | +15.1% | -5.3% | 14.9 | 0.41% |
| Greedy DR uplift | +2.80 | -1.35 | -4.7% | +6.2% | 11.0 | 0.53% |
| DR policy tree (d=3) | +2.02 | -4.03 | -13.9% | -2.3% | 10.8 | 0.54% |
| Constrained LP | +2.56 | +0.49 | +1.6% | +35.2% | 9.2 | 0.52% |
| LP + guardrails | +2.05 | +0.64 | +2.2% | +4.5% | 12.0 | 0.41% |

Logging policy for reference: forced rollout +0.00 NT$/account-month, margin 12.3 NT$ per 1k EAD, 90-day loss 0.41%. Forced rollout: the policy takes over from cycle 6 (after the training window and embargo), read on cycles 9-11, 3 simulator seeds, paired against the logging policy.
