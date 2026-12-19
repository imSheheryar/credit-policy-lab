-- Point-in-time feature contract.
-- For a decision at billing cycle d, ONLY snapshots with snapshot_month < d are visible.
-- Outcomes of past decisions are never used as features.

{{ config(materialized='table', tags=['features']) }}

with decisions as (
    select decision_month, account_id
    from {{ ref('stg_decisions') }}
),

snap as (
    select * from {{ ref('stg_snapshots') }}
),

-- latest statement strictly before the decision month (as-of join)
latest as (
    select
        d.decision_month,
        d.account_id,
        s.snapshot_month as latest_snapshot_month,
        s.credit_limit,
        s.statement_balance,
        s.utilization,
        s.spend_30d,
        s.payment_30d,
        s.dpd_months,
        s.promo_active,
        s.promo_months_remaining,
        s.bureau_score,
        s.tenure_months
    from decisions d
    join snap s
      on s.account_id = d.account_id
     and s.snapshot_month < d.decision_month
    qualify row_number() over (
        partition by d.decision_month, d.account_id
        order by s.snapshot_month desc
    ) = 1
),

-- rolling behaviour over the last 3 statements before the decision
hist3 as (
    select
        d.decision_month,
        d.account_id,
        avg(s.spend_30d) as spend_3m_avg,
        avg(s.utilization) as util_3m_avg,
        avg(s.payment_30d / nullif(s.statement_balance + s.payment_30d, 0)) as pay_ratio_3m
    from decisions d
    join snap s
      on s.account_id = d.account_id
     and s.snapshot_month < d.decision_month
     and s.snapshot_month >= d.decision_month - 3
    group by 1, 2
),

-- delinquency and promo usage over the last 6 statements
hist6 as (
    select
        d.decision_month,
        d.account_id,
        max(s.dpd_months) as max_dpd_6m,
        sum(case when s.dpd_months >= 1 then 1 else 0 end) as dpd_count_6m,
        sum(s.promo_active) as promo_months_6m
    from decisions d
    join snap s
      on s.account_id = d.account_id
     and s.snapshot_month < d.decision_month
     and s.snapshot_month >= d.decision_month - 6
    group by 1, 2
),

-- lagged history for score / utilization trends and CLI counts
history as (
    select
        account_id,
        snapshot_month,
        credit_limit,
        bureau_score,
        utilization,
        lag(credit_limit) over (partition by account_id order by snapshot_month) as prev_limit
    from snap
),

cli_counts as (
    select
        d.decision_month,
        d.account_id,
        sum(case when h.credit_limit > h.prev_limit then 1 else 0 end) as cli_count_12m
    from decisions d
    join history h
      on h.account_id = d.account_id
     and h.snapshot_month < d.decision_month
     and h.snapshot_month >= d.decision_month - 12
    group by 1, 2
),

lagged as (
    select
        d.decision_month,
        d.account_id,
        max(case when h.snapshot_month = d.decision_month - 3 then h.bureau_score end) as score_3m_ago,
        max(case when h.snapshot_month = d.decision_month - 6 then h.utilization end) as util_6m_ago
    from decisions d
    join history h
      on h.account_id = d.account_id
     and h.snapshot_month in (d.decision_month - 3, d.decision_month - 6)
    group by 1, 2
)

select
    l.decision_month,
    l.account_id,
    a.age,
    a.region,
    a.device,
    a.household_member,
    -- static
    a.tenure_months_at_open,
    -- point-in-time snapshot
    l.latest_snapshot_month,
    l.bureau_score,
    l.credit_limit,
    ln(l.credit_limit) as log_credit_limit,
    l.statement_balance,
    l.statement_balance / nullif(l.credit_limit, 0) as balance_to_limit,
    l.utilization,
    l.spend_30d,
    l.spend_30d / nullif(l.credit_limit, 0) as spend_to_limit,
    l.payment_30d,
    l.dpd_months,
    l.promo_active,
    l.promo_months_remaining,
    l.tenure_months,
    1 - l.utilization as headroom,
    -- rolling behaviour
    h3.spend_3m_avg,
    l.spend_30d / nullif(h3.spend_3m_avg, 0) - 1 as spend_trend,
    h3.util_3m_avg,
    h3.pay_ratio_3m,
    h.max_dpd_6m,
    h.dpd_count_6m,
    h.promo_months_6m,
    -- trends
    l.bureau_score - coalesce(g.score_3m_ago, l.bureau_score) as score_change_3m,
    l.utilization - coalesce(g.util_6m_ago, l.utilization) as util_trend_6m,
    coalesce(c.cli_count_12m, 0) as cli_count_12m
from latest l
join {{ ref('stg_accounts') }} a
  on a.account_id = l.account_id
join hist3 h3
  on h3.decision_month = l.decision_month and h3.account_id = l.account_id
join hist6 h
  on h.decision_month = l.decision_month and h.account_id = l.account_id
left join lagged g
  on g.decision_month = l.decision_month and g.account_id = l.account_id
left join cli_counts c
  on c.decision_month = l.decision_month and c.account_id = l.account_id
