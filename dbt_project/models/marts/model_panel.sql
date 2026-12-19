-- Analysis-ready decision panel: point-in-time features + logged action + observed outcomes.
-- Split assignment enforces a 90-day outcome-window embargo between train and test months.

{{ config(materialized='table', tags=['features']) }}

{% set train = var('train_months') %}
{% set embargo = var('embargo_months') %}
{% set test = var('test_months') %}

select
    f.*,
    d.offer_action,
    d.applied_action,
    d.granted_flag,
    o.spend_30d as spend_next_30d,
    o.revolving_balance_30d as revolving_balance_next_30d,
    o.exposure_30d as exposure_next_30d,
    o.interest_income,
    o.interchange,
    o.funding_cost,
    o.promo_fee,
    o.fraud_loss,
    o.cash_margin,
    o.default_next_30d,
    o.default_90d,
    case
        when f.decision_month between {{ train[0] }} and {{ train[1] }} then 'train'
        when f.decision_month between {{ embargo[0] }} and {{ embargo[1] }} then 'embargo'
        when f.decision_month between {{ test[0] }} and {{ test[1] }} then 'test'
        else 'unassigned'
    end as split
from {{ ref('feat_decision_snapshots') }} f
join {{ ref('stg_decisions') }} d
  on d.decision_month = f.decision_month and d.account_id = f.account_id
join {{ ref('stg_outcomes') }} o
  on o.decision_month = f.decision_month and o.account_id = f.account_id
