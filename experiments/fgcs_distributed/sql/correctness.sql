-- 1) Same input row must give the same prediction on every path within a run.
SELECT 'prediction_mismatch' AS check_name, run_id, COUNT(*) AS n_bad
FROM (
  SELECT run_id, stream, seq, COUNT(DISTINCT prediction) AS k, ANY_VALUE(input_row) AS r
  FROM dash_dist.requests WHERE ok
  GROUP BY run_id, stream, seq
  HAVING k > 1
)
GROUP BY run_id
UNION ALL
-- 2) Final Redis list per stream must be identical across Redis-backed paths.
SELECT 'final_list_mismatch', run_id, COUNT(*)
FROM (
  SELECT run_id, stream, COUNT(DISTINCT list_sha256) AS k
  FROM dash_dist.finals GROUP BY run_id, stream HAVING k > 1
)
GROUP BY run_id
UNION ALL
-- 3) Requests on one stream must be measured in sequence order (no reordering).
SELECT 'stream_order_violation', run_id, COUNT(*)
FROM (
  SELECT run_id, path, stream, seq,
         LAG(seq) OVER (PARTITION BY run_id, path, stream ORDER BY wall_end_ns) AS prev
  FROM dash_dist.requests
)
WHERE prev IS NOT NULL AND seq <= prev
GROUP BY run_id
UNION ALL
-- 4) Errors per run (failed requests are kept in the table).
SELECT 'request_errors', run_id, COUNTIF(NOT ok)
FROM dash_dist.requests GROUP BY run_id HAVING COUNTIF(NOT ok) > 0
UNION ALL
-- 5) Final Redis list must equal the independent reference window.
SELECT 'reference_window_mismatch', run_id, COUNTIF(NOT ref_match)
FROM dash_dist.finals GROUP BY run_id HAVING COUNTIF(NOT ref_match) > 0;
