select
    decision_month,
    account_id,
    spend_30d,
    revolving_balance_30d,
    exposure_30d,
    interest_income,
    interchange,
    funding_cost,
    promo_fee,
    fraud_loss,
    cash_margin,
    default_next_30d,
    default_90d,
    default_month_offset
from {{ source('raw', 'outcomes') }}
