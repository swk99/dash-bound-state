# DASH Distributed Experiment Plan (FGCS)

## 0. Scope and Research Question

This plan extends the existing DASH evaluation to remote state placement and multiple concurrent clients. **The dataset, preprocessing, model and lookup paths (A/B1/B2/B3/B4) are unchanged.** Only the Redis placement, the number of client processes, and the run coordination and logging change.

**Research question.** When the same state is maintained and the same predictions are produced, how do remote placement of the state store and increasing client concurrency affect the latency and throughput of each state-access path?

**Contribution statement (FGCS).** For streaming inference with externalised state, we compare access paths that deliver identical predictions and identical stored state, and quantify how placement and concurrency change their latency and throughput.

The paper must show this with results: the share of state access in total request cost, and how the bottleneck moves as placement and concurrency change. Rewording the contribution does not by itself answer the "this is a Redis access-pattern benchmark" objection.

## 1. What Is Kept and What Changes

| Item | Design |
|---|---|
| Input | The 75 verified source files, identical SHA-256 |
| Preprocessing and split | Existing deduplication, chronological split, 30-row purge |
| Model | Fixed `workload.npz` from the completed GCP run; no retraining |
| Paths | A / B1 / B2 / B3 / B4 |
| Storage format | 6 float32 features, 24 bytes per vector |
| Redis update | Existing Lua `LPUSH + LTRIM` |
| Window W | 10, 30, 60, 120 entries |
| Numerical libraries | Single-threaded |
| **Changed** | Redis host configuration, stream-to-process assignment, run synchronisation, request-level logging |
| **Excluded** | WAF, admission control, kdb+, Redis Cluster, GKE, fault recovery, open-loop load |

The model is loaded from the fixed artefact in every run, and its file hash is recorded, so that differences are attributable to placement and concurrency.

## 2. Compared Paths

| Path | Behaviour |
|---|---|
| A | Update Redis, then infer on the current vector held by the client |
| B1 | Update, read the full window, decode, infer |
| B2 | Infer locally on the current vector; no Redis access |
| B3 | Update, read the latest single vector, infer |
| B4 | Single Lua call that updates and returns the latest vector, then infer |

Primary contrasts:

- **B1 − B3**: same command count, different response size and decoding work.
- **B3 − B4**: effect of fusing a separate read into one Lua call.
- **B3 − A**: cost of re-reading the current vector from external state.
- **B2**: local-inference reference only. It keeps no external state and is not claimed as a functionally equivalent alternative.

## 3. Infrastructure

- Cloud: GCP free-trial project, single region **europe-west2** (low VM prices; GCS free tier applies only to US regions). Region is not an experimental variable.
- **Budget constraint:** the free trial limits Compute Engine to 8 concurrent vCPUs. All VMs together stay within 8 vCPUs.
- Redis: one dedicated **n2-standard-2** VM, fixed version, persistence setting and memory policy across all conditions. Any change in these is treated as a separate condition.
- Worker VMs: **3 × n2-standard-2** (total 8 vCPUs with Redis). n2 is used instead of e2 for a fixed CPU platform. **Processes per VM never exceed vCPUs (max 2 per VM).**
- On-demand VMs only, no Spot: preemption would interrupt runs and complicate repeat accounting.
- Placement policy (e.g. compact placement for same-zone VMs): chosen once, held constant across all repeats, and recorded.
- Input replay and inference run inside each worker process, as in the original DASH. No separate load generator or HTTP API, to avoid mixing transport and serialisation cost into the measurement.
- L2 cross-zone traffic is billed by GCP; check current pricing before running.
- **BigQuery** (existing project) stores all raw records, resource metrics and environment metadata, and runs the aggregation queries (§11). BigQuery is **never on the measured request path**; see §10a.

### Placements

| Placement | Configuration | Purpose |
|---|---|---|
| L0 | Redis on the worker VM, loopback | Baseline linking to earlier results |
| L1 | Separate Redis VM, same zone | Effect of remote state access |
| L2 | Separate Redis VM, different zone, same region | Effect of placement distance |

L0 → L1 differences include resource separation as well as network effects. They are not interpreted as pure RTT.

## 4. Experiment E1 — Remote Placement (required)

| Setting | Value |
|---|---|
| Worker processes | 1 |
| Placement | L0, L1, L2 |
| W | 10, 30, 60, 120 |
| K (streams) | 1, 100 |
| Paths | 5 |
| Repeats | 10 (final value fixed after pilot, §8) |
| Warmup | 200 requests per path × condition |
| Measurement | 5,000 requests per path × condition × repeat |

Planned measured requests: 3 × 4 × 2 × 5 × 10 × 5,000 = **6,000,000**.

- Earlier GCP results are kept as historical reference. **L0 is re-measured in the same campaign** and paired with L1/L2.
- The order of placement, condition and path is randomised in advance within each repeat. Only one condition runs at a time.

## 5. Experiment E2a — Concurrency Sweep (finding the bottleneck)

Fixed: 3 worker VMs, 1 Redis VM, same zone (L1), W = 30, K = 100. Only the total number of client processes C changes.

| C | Processes per VM |
|---:|---|
| 1 | 1 / 0 / 0 |
| 2 | 1 / 1 / 0 |
| 4 | 2 / 1 / 1 |
| 6 | 2 / 2 / 2 |

- At C = 1, 2 and 4, the VMs used (and which VM hosts 2 processes at C = 4) rotate across repeats.
- The sweep is limited to **C ≤ 6** by the 8-vCPU budget. Results are reported as valid for this range only.
- Each process holds one independent Redis connection and issues one synchronous request at a time.
- **Saturation is not judged by CPU = 100% alone.** Bottlenecks are classified from throughput plateau, latency growth, and client and server resource state together.
- If no saturation is observed at C = 6, we report: "No saturation was observed within the measured range (C ≤ 6)."
- That Redis saturates, and that path differences peak at saturation, are **hypotheses to be tested**, not expected results.

## 6. Experiment E2b — Placement at Fixed Concurrency

Fixed: C = 2, L1, W = 30, K = 100. Only the spread across VMs changes.

| Worker VMs | Processes per VM |
|---:|---|
| 1 | 2 |
| 2 | 1 / 1 |

- This separates concurrency effects from physical placement effects.
- More VMs also means more total client resources, so this is **not** an equal-resource-budget efficiency comparison.
- With 1 VM × 2 processes, both processes share one NIC and network path to Redis. Differences may reflect NIC sharing, and this is stated as an interpretation limit.

## 7. Input Assignment

1. Generate the per-stream input sequence once, independent of the number of processes.
2. Assign streams to processes: owner(s) = s mod C.
3. Each stream is updated by exactly one process; no concurrent requests on the same stream.
4. Every stream receives the same vectors in the same order regardless of C.
5. All processes finish prefill and warmup before measurement starts.

K = 100 is kept for continuity with E1. Because 100 is not divisible by 6, some processes own 16 streams and others 17. Per-process stream counts and request counts are recorded.

## 8. Pilot and Measurement Length

The original E2 volume (20,000 requests per condition × path × repeat) gives ~3,333 requests per process at C = 6, which may still be too short to observe a sustained saturated regime.

Before the main runs, a separate pilot determines:

- warmup length needed for stability,
- measurement length per condition,
- number of repeats.

These values are **fixed before the main experiment**. Repeats are not added until results become favourable or a confidence interval excludes zero. The 9,000,000-request total from the earlier plan is therefore not fixed; the final volume is set after the pilot.

## 9. Load Model and Latency Definition

Closed-loop load, as in the original DASH: each process issues its next request when the previous one completes.

Scope statement:

> We measure the service time and throughput of requests completed at a given concurrency. We do not estimate queueing delay or deadline performance for a service with an externally fixed arrival rate.

Coordinated omission is acknowledged as a limitation. Any later claim about protecting tail deadlines under overload requires a separate open-loop experiment.

Measurement boundary:

T_total = T_state + T_inference

- **Total latency**: from just before selecting the current vector to prediction complete.
- **State latency**: Redis call, response, and decoding.
- **Excluded**: input reading, training, prefill, warmup, result-file writing.
- Latency is measured with each process's monotonic clock. Timestamps from different VMs are never subtracted.

**Throughput (E2a/E2b)** is computed by a coordinator over the **common active window**, the interval during which all processes are active. This avoids tail effects from processes that own more streams. Start skew, end skew and total run interval are recorded.

## 10. Required Records and Correctness Checks

| Area | Recorded items |
|---|---|
| Raw requests | run, repeat, path, process, VM, stream, sequence, input row, latency (total/state/inference), prediction, success/error |
| Correctness | identical inputs and predictions across paths, per-stream ordering, final Redis list contents |
| Environment | code, model and input hashes; VM types and zones; CPU model; OS; package versions |
| Redis | version, persistence, memory policy, connection count, memory, CPU (per thread where available) |
| Worker | CPU, run-queue length, RSS, CPU steal, process start/end |
| Network | separately measured RTT distribution, connection reuse settings |

Failed repeats are not deleted. Failures are logged, and results are not summarised as if complete using only successful requests.

## 10a. Data Pipeline (VM → GCS → BigQuery)

**Principle:** nothing leaves the VM during measurement. Workers buffer records in memory and write local Parquet files only after the measurement window closes, so upload and network cost never enter latency or throughput.

1. **During a run:** each process appends request records to an in-memory buffer. A lightweight sampler (1 s interval) records worker CPU, run queue, RSS and CPU steal; the Redis VM runs its own sampler (Redis `INFO`, CPU per thread, memory, connections).
2. **After a run:** each process writes `run_id/process_id.parquet` to local disk, with a SHA-256 checksum.
3. **After each repeat (between conditions):** files are copied to a GCS bucket, then loaded into BigQuery with `bq load --source_format=PARQUET`. The next condition starts only after upload finishes and the VMs are idle again.
4. **Load check:** row counts in BigQuery must equal the per-process counts in the run manifest; a mismatch marks the run as incomplete (not deleted).

The GCS bucket and BigQuery dataset are in the same region as the VMs.

### BigQuery dataset `dash_dist`

| Table | Grain | Key columns |
|---|---|---|
| `runs` | one row per run | run_id, experiment (E1/E2a/E2b), repeat, placement, W, K, C, vm_layout, path, start/end (monotonic + wall), code/model/input hashes, status |
| `requests` | one row per request | run_id, process_id, vm, stream, seq, input_row, t_total_ns, t_state_ns, t_infer_ns, prediction, ok, error |
| `worker_metrics` | per VM per second | run_id, vm, cpu, run_queue, rss, steal |
| `redis_metrics` | per second | run_id, cpu_main, cpu_io_threads, used_memory, connected_clients, ops_per_sec |
| `rtt` | per probe | campaign_id, placement, rtt_ns |
| `environment` | per VM per campaign | vm, machine_type, zone, cpu_model, os, package versions, Redis config |

`requests` is partitioned by ingestion date and clustered by `run_id, path`.

### Division of work

- **BigQuery (SQL):** per-repeat P50/P99 with requests pooled within a repeat (`APPROX_QUANTILES` for exploration, exact quantiles via `PERCENTILE_CONT` for reported numbers), throughput over the common active window, error rates, correctness checks (prediction equality across paths, per-stream order), and joins with resource metrics.
- **Python (on a separate analysis VM or locally):** paired bootstrap confidence intervals and I_placement, computed from the per-repeat table exported from BigQuery. The bootstrap is run outside BigQuery because it resamples repeats, which is small data.

Reported numbers are computed with exact quantiles, and the SQL used for every table and figure is saved in the repository.

## 11. Analysis Plan

**Primary metrics**

1. Per-repeat P50 and P99.
2. Paired latency differences B1 − B3 and B3 − B4.
3. Total and per-process throughput (E2a, E2b).
4. Error rate and correctness mismatches.
5. Worker and Redis resource usage.

**Statistics**

- Unit of inference: the repeat.
- P99 is computed by **pooling all requests within a repeat**, not by averaging per-process P99.
- Paired bootstrap 95% confidence intervals at the repeat level. Processes within a repeat are not treated as independent replicates.
- Per-process P99 distributions are reported in an appendix to expose noise concentrated on particular VMs.

**Placement interaction**

I_placement = (B3 − B4)_remote − (B3 − B4)_local

This shows how the benefit of command fusion changes under remote placement. It is not an estimate of pure network RTT.

**P99.9 is excluded from primary metrics.** At 5,000 requests per repeat, the top 0.1% is about 5 requests and is unstable.

## 12. Code Changes

`DASH_four_checks.py` is preserved. A separate distributed experiment script adds only:

- `--redis-host`, `--redis-port`
- `--workload` to load the fixed model
- `--worker-id`, `--workers` (process index and total C)
- a shared replay manifest independent of C
- run readiness and start synchronisation via a coordinator
- request-level logging including failures
- local Parquet writer and metric samplers (worker and Redis)
- uploader to GCS and `bq load`, with row-count verification
- SQL files for the BigQuery aggregation, plus a Python bootstrap script

## 13. Execution Order

1. Provision Redis and worker VMs, the GCS bucket and the `dash_dist` BigQuery dataset (same region); record environment.
2. Measure baseline RTT distributions (L1, L2).
3. Pilot: fix warmup, measurement length, repeats.
4. E1 (L0/L1/L2).
5. E2a (C = 1, 2, 4, 6).
6. E2b (1 vs 2 VMs at C = 2).
7. Verify BigQuery row counts, run correctness queries, compute aggregates in SQL, bootstrap in Python.
8. Delete all VMs and disks.

## 14. Cost Control (free trial)

- Rough estimate: n2-standard-2 ≈ $0.1/h, so 4 VMs ≈ $0.4/h; ~30 h of runs ≈ $15. Check current prices before starting.
- BigQuery: ~9M request rows (< 1 GB) stay within the free tier (10 GB storage, 1 TB queries per month).
- GCS: bucket in europe-west2 to use the 5 GB free tier; delete staged Parquet files after loading.
- Cross-zone traffic (L2): a few GB, a few cents.
- Stop VMs between experiment blocks (only disk is billed while stopped).
- Set a billing budget alert at $30.

---
## Revision 2026-12-21 (supersedes earlier region, dataset and quota statements)

- **Region** London `europe-west2`; zones overridable via `ZONE_A`/`ZONE_B` env (`ZONE_RESOURCE_POOL_EXHAUSTED` seen in `-a` for n2-standard-2).
- **Quota** global 12 vCPUs, usage 0; experiment budget stays at 8 concurrent vCPUs.
  E1: 2 Redis VMs + 1 worker (6 vCPUs). E2: 1 Redis VM + 3 workers (8 vCPUs). All `n2-standard-2`, on demand.
- **Data** `november2025`: 2,438 Parquet files (~205.46 MiB, 2,437,999 rows, 2025-11-01..2025-11-30 UTC) at
  `gs://dash-fgcs-dataset-2026/btcusdt_2`; `original75`: 75 files, 74,855 rows, 2026-01-23..2026-02-11.
  168 (november) / 2 (original75) rows share a timestamp with a neighbouring row but carry different values
  (separate aggregation chunks); they are kept in file order, as in the original replication.
- **Measurement length** E1 5,000 and E2 20,000 requests per path/repeat initially; frozen only after the pilot.
- **Replay** measured input indices are fixed across W (120-row reserved prefix; only prefill length varies with W).
- **Holdout** `--test-start-utc` is mandatory. The repository does not record the original training interval:
  `train_2.py` splits `labeled_train.parquet` (not in the repo) by `val_ratio=0.2` with a horizon gap, and the
  2026-10-02 replication replayed all 74,855 rows from index 0 without a holdout. The boundary is therefore
  **unresolved** and must be supplied from the training data; it is not guessed here.
- **Run status** `ok` only if every process exits 0, row count equals `meas x paths`, no request failed and every
  final Redis list equals the independent reference window; otherwise `failed`/`incomplete`.


## Historical replay protocol amendment (2026-12-21)

For system-only evaluation, explicitly pass `--dataset november2025 --test-start-utc historical-replay`. This reserved literal selects all chronologically sorted, exact-row-deduplicated feature rows, with no holdout cutoff or purge. Same-second distinct rows remain in stable order. It is not a timestamp and does not establish out-of-sample prediction validity. Frozen models, scaler, thresholds, and engines are unchanged. The original timestamp mode remains available only for independently verified pre-purge boundaries. The original75 snapshot has 74,855 raw rows, whereas test_metrics.py requests 230,000 btcusdt_1 rows; their equivalence and actual training invocation are unverified. November2025 contains 2,437,999 raw rows from November 2025 and is a historical system workload, not a verified future test set. Use identical replay mode and dataset across pilot and main comparisons; do not mix modes in analysis. Pilot: `python coordinator.py --block E1 --dataset november2025 --test-start-utc historical-replay --repeats 1 --warm 200 --meas 500 --campaign e1-pilot-replay-20261221 --no-upload`. This amendment supersedes conflicting holdout-only instructions for system-only experiments.
