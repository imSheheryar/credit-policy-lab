-- Fails if any decision uses a snapshot that is not strictly before the decision month,
-- or does not use the most recent available snapshot.

select *
from {{ ref('feat_decision_snapshots') }}
where latest_snapshot_month >= decision_month
   or latest_snapshot_month <> decision_month - 1
