-- Appendix: per-process P99, to expose noise concentrated on one VM.
SELECT DISTINCT experiment, repeat, C, vm_layout, path, proc_id, vm, run_id,
  PERCENTILE_CONT(t_total_ns, 0.99) OVER w / 1e6 AS p99_ms,
  COUNT(*) OVER w AS n
FROM dash_dist.requests
WHERE ok AND experiment IN ('E2a', 'E2b')
WINDOW w AS (PARTITION BY run_id, path, proc_id, vm, experiment, repeat, C, vm_layout)
ORDER BY experiment, C, vm_layout, path, repeat, proc_id;
