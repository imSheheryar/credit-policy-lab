select
    decision_month,
    account_id,
    offer_action,
    applied_action,
    granted_flag
from {{ source('raw', 'decisions') }}
