-- Fails if the 90-day outcome window of any train decision overlaps with the test period,
-- i.e. train_max_month + outcome_window_months >= test_min_month.

with bounds as (
    select
        max(case when split = 'train' then decision_month end) as train_max,
        min(case when split = 'test' then decision_month end) as test_min,
        max(case when split = 'embargo' then decision_month end) as embargo_max,
        min(case when split = 'embargo' then decision_month end) as embargo_min
    from {{ ref('model_panel') }}
)

select *
from bounds
where train_max + {{ var('outcome_window_months') }} >= test_min
   or train_max >= embargo_min
   or embargo_max >= test_min
