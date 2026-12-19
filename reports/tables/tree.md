| Leaf rule | Action | Share | DR value CLI | DR value promo |
|---|---|---|---|---|
| `util_3m_avg <= 0.0175 AND bureau_score <= 522` | cli_plus_15pct | 1.9% | +6.93 | -10.78 |
| `util_3m_avg <= 0.0175 AND bureau_score > 522 AND log_credit_limit <= 8.05` | cli_plus_15pct | 2.7% | +0.44 | -2.00 |
| `util_3m_avg <= 0.0175 AND bureau_score > 522 AND log_credit_limit > 8.05` | promo_apr_6m | 6.5% | +2.29 | +18.09 |
| `util_3m_avg > 0.0175 AND promo_active <= 0 AND pay_ratio_3m <= 0.768` | cli_plus_15pct | 77.9% | +9.22 | -18.33 |
| `util_3m_avg > 0.0175 AND promo_active <= 0 AND pay_ratio_3m > 0.768` | promo_apr_6m | 4.1% | +6.74 | +13.46 |
| `util_3m_avg > 0.0175 AND promo_active > 0 AND log_credit_limit <= 7.93` | cli_plus_15pct | 2.9% | +0.03 | -3.70 |
| `util_3m_avg > 0.0175 AND promo_active > 0 AND log_credit_limit > 7.93` | promo_apr_6m | 4.1% | +0.37 | +14.10 |
