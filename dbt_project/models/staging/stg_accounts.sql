select
    account_id,
    age,
    tenure_months_at_open,
    initial_bureau_score,
    initial_credit_limit,
    initial_utilization,
    region,
    device,
    case when household_id >= 0 then true else false end as household_member
from {{ source('raw', 'accounts') }}
