-- Per-repeat latency per path. Requests of all processes in a repeat are pooled
-- (no averaging of per-process quantiles). Exact quantiles via PERCENTILE_CONT.
-- Runs whose load check is not ok are kept and flagged, not dropped.
WITH r AS (
  SELECT q.*, IFNULL(ru.load_check, 'missing_run_record') AS load_check
  FROM dash_dist.requests q
  LEFT JOIN (SELECT run_id, ANY_VALUE(load_check) AS load_check FROM dash_dist.runs GROUP BY run_id) ru
  USING (run_id)
  WHERE q.ok
)
SELECT DISTINCT
  experiment, repeat, placement, W, K, C, vm_layout, path, run_id, load_check,
  COUNT(*) OVER w AS n_ok,
  PERCENTILE_CONT(t_total_ns, 0.50) OVER w / 1e6 AS p50_ms,
  PERCENTILE_CONT(t_total_ns, 0.99) OVER w / 1e6 AS p99_ms,
  PERCENTILE_CONT(t_state_ns, 0.50) OVER w / 1e6 AS state_p50_ms,
  PERCENTILE_CONT(t_state_ns, 0.99) OVER w / 1e6 AS state_p99_ms,
  AVG(t_state_ns / t_total_ns) OVER w AS state_share_mean
FROM r
WINDOW w AS (PARTITION BY experiment, repeat, placement, W, K, C, vm_layout, path, run_id)
ORDER BY experiment, placement, W, K, C, vm_layout, path, repeat;
