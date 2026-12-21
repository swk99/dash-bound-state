-- E2a/E2b throughput over the common active window: the interval in which every
-- process of the run is measuring a given path (latest start to earliest end).
-- Wall clocks are used only for these window bounds (GCP VMs are NTP-synced);
-- latency itself always comes from each process's monotonic clock.
WITH bounds AS (
  SELECT run_id, path,
         MAX(start_wall_ns) AS win_start, MIN(end_wall_ns) AS win_end,
         MAX(start_wall_ns) - MIN(start_wall_ns) AS start_skew_ns,
         MAX(end_wall_ns) - MIN(end_wall_ns) AS end_skew_ns,
         COUNT(*) AS n_proc
  FROM dash_dist.marks
  GROUP BY run_id, path
),
eng AS (  -- marks store short path codes; requests store engine names
  SELECT 'A' AS code, 'A_ProposedStateful' AS path UNION ALL SELECT 'B1', 'B1_RedisFetch'
  UNION ALL SELECT 'B2', 'B2_InMemoryRecompute' UNION ALL SELECT 'B3', 'B3_LatestFetch'
  UNION ALL SELECT 'B4', 'B4_FusedLua'
)
SELECT q.experiment, q.repeat, q.C, q.vm_layout, q.path, q.run_id,
       b.n_proc, b.start_skew_ns / 1e6 AS start_skew_ms, b.end_skew_ns / 1e6 AS end_skew_ms,
       (b.win_end - b.win_start) / 1e9 AS window_s,
       COUNTIF(q.ok AND q.wall_end_ns BETWEEN b.win_start AND b.win_end) AS done_in_window,
       SAFE_DIVIDE(COUNTIF(q.ok AND q.wall_end_ns BETWEEN b.win_start AND b.win_end),
                   (b.win_end - b.win_start) / 1e9) AS throughput_rps,
       SAFE_DIVIDE(COUNTIF(q.ok AND q.wall_end_ns BETWEEN b.win_start AND b.win_end),
                   (b.win_end - b.win_start) / 1e9) / b.n_proc AS per_process_rps
FROM dash_dist.requests q
JOIN eng e ON q.path = e.path
JOIN bounds b ON b.run_id = q.run_id AND b.path = e.code
WHERE q.experiment IN ('E2a', 'E2b')
GROUP BY q.experiment, q.repeat, q.C, q.vm_layout, q.path, q.run_id,
         b.n_proc, b.start_skew_ns, b.end_skew_ns, b.win_start, b.win_end
ORDER BY q.experiment, q.C, q.vm_layout, q.path, q.repeat;
