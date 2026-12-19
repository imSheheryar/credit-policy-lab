-- Monthly statement snapshots: snapshot_month m describes the state at the *end* of month m.
-- A decision for billing cycle d may only use snapshots with snapshot_month < d (strict).
select
    snapshot_month,
    account_id,
    credit_limit,
    statement_balance,
    utilization,
    spend_30d,
    payment_30d,
    dpd_months,
    promo_active,
    promo_months_remaining,
    bureau_score,
    tenure_months
from {{ source('raw', 'snapshots') }}
