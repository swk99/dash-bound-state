# DASH E3 — Factorial experiment and execution record

**Record date:** 22 December 2026 (UTC)  
**Implementation:** `fgcs-factorial-e3`, benchmark commit `bf9aa9b1a20e7fc3415d3429d6f5169e5f00abe9`  
**Base:** `fgcs-distributed-v2`, commit `56de21a2d2d00eef66e0f5f04886119bd4c87daf`  
**Status:** Pilot run completed (12/12 conditions reported OK); campaign-wide pilot audit and main campaign remain to be confirmed.  
**Protocol:** [E3_FACTORIAL.md](E3_FACTORIAL.md)

## 1. Motivation and contribution

E1 established that full-window retrieval overhead and additional-exchange overhead respond differently to state placement. However, the original B1–B3–B4 sequence does not contain the full-window/fused-exchange cell. E3 adds this missing experimental control (B5), making retrieval granularity and exchange fusion a crossed 2 × 2 design.

The main contribution is an empirical characterisation of placement-dependent access-path trade-offs under a common logical bounded-state size, holding model, input, prediction and final stored state fixed. E3 tests whether the relative benefit of reducing retrieval or fusing exchanges depends on placement, window length and the other factor. It does not assume any nonzero interaction or favourable outcome.

The original E2a/E2b experiments remain the secondary contribution: concurrent bounded-state inference and worker resource contention under a same-zone Redis deployment. E3 is not a concurrency sweep, a new scheduling algorithm or a claim that bounded state guarantees bounded latency.

## 2. Path implementation

| Retrieval granularity | Separate update/read | Fused update/read |
|---|---|---|
| Full window | B1: existing Lua LPUSH/LTRIM, then LRANGE | B5: LPUSH/LTRIM/LRANGE in one Lua invocation |
| Latest vector | B3: existing Lua LPUSH/LTRIM, then LINDEX 0 | B4: LPUSH/LTRIM/LINDEX 0 in one Lua invocation |

B5 retains B1's full-window decoding and NumPy stacking, then uses the newest vector for the same two-stage classifier. No new features, scaler, thresholds, training, Redis storage format or prediction logic are introduced. A and B2 retain their roles in E1/E2, but are not factorial cells in E3.

For K logical streams, each with at most W six-feature float32 vectors, logical payload is at most 24KW bytes, excluding Redis metadata and allocator overhead. The paths differ in retrieval granularity and command organisation; neither contrast isolates pure network RTT, pure transfer, nor Lua execution in isolation.

### Code changes

| File | Change |
|---|---|
| `engines_ext.py` | Adds B5 FusedWindowEngine |
| `dist_worker.py` | Adds B5 mapping and E3 protocol validation; reuses original replay and logging |
| `coordinator.py` | Adds E3 matrix, seeded path/condition randomisation, run validation and stop-on-incomplete policy |
| `analysis/factorial.py` | Validates manifests, paired inputs/decisions, reference windows and provenance; calculates factorial contrasts and repeat bootstrap intervals |
| `tests/test_engines_ext.py` | Adds B5 prediction and per-tick window tests |
| `tests/test_factorial.py` | Matrix, contrast, integrity and bootstrap tests |
| `E3_FACTORIAL.md` | Full execution and analysis protocol |

Original E1/E2 path sets, frozen core code and earlier results are retained. New B5 observations must not be directly paired with historical E1 observations; E3 remeasures B1/B3/B4 in the same campaign.

## 3. Infrastructure and dataset

Existing London GCP topology: dash-w1 and dash-redis-a in europe-west2-b; dash-redis-b in europe-west2-c, using n2-standard-2 instances as in E1. L0 uses loopback, L1 a dedicated same-zone Redis VM, and L2 a dedicated cross-zone Redis VM. Confirm actual VM configuration, CPU model and Redis version in run metadata; no new cloud allocation is asserted here. All paths use closed-loop synchronous requests and one worker process.

November 2025 BTCUSDT archive: 2,438 Parquet files and 2,437,999 raw rows in the original inspection. Frozen XGBoost inference artefacts, historical-replay mode, existing deduplication/stable chronological order, fixed replay schedule and 120-row prefill reserve are unchanged. This is a system workload, not an out-of-sample forecasting test; original training provenance remains incomplete.

## 4. Experiment matrix

| Parameter | Pilot | Main (planned) |
|---|---:|---:|
| Placements | L0/L1/L2 | L0/L1/L2 |
| Window W | 10, 30, 60, 120 | 10, 30, 60, 120 |
| Logical streams K | 100 | 100 |
| Client processes C | 1 | 1 |
| Paths | B1/B3/B4/B5 | B1/B3/B4/B5 |
| Repeats | 1 | 10 |
| Warmup per path | 200 | 200 |
| Measured requests per path | 500 | 5,000 |
| Runs | 12 | 120 |
| Measured requests (expected) | 24,000 | 2,400,000 |
| Final Redis list checks (expected) | 4,800 | 48,000 |

Pilot observations are excluded from main inference. Settings are fixed before the main run. Incomplete or duplicate conditions are not silently discarded; retain failed records and investigate.

## 5. Pilot execution evidence

User-supplied terminal logs from 22 December 2026:

- Benchmark commit checkout: bf9aa9b.
- Redis connectivity L0/L1/L2: PONG, PONG, PONG.
- Four factorial unit tests: passed.
- Main dry-run: 120 conditions.
- Dataset verification: 2,438 files, zero data mismatches, no unexpected files, no artefact mismatches and no frozen-code mismatches.
- Pilot campaign: `e3-pilot`, output `~/dash-e3-pilot`.
- All twelve runs were reported OK by the coordinator (per-run request count, prediction/gate equality and final-list checks).

| Start UTC | Placement | W | Status | Run duration (s) |
|---|---|---:|---|---:|
| 15:28:50 | L1 | 60 | OK | 54.0 |
| 15:29:44 | L0 | 10 | OK | 12.0 |
| 15:29:56 | L2 | 10 | OK | 23.3 |
| 15:30:20 | L1 | 10 | OK | 12.5 |
| 15:30:32 | L2 | 30 | OK | 52.9 |
| 15:31:25 | L1 | 120 | OK | 69.6 |
| 15:32:35 | L2 | 120 | OK | 144.9 |
| 15:35:00 | L0 | 30 | OK | 21.4 |
| 15:35:21 | L2 | 60 | OK | 86.0 |
| 15:36:47 | L1 | 30 | OK | 22.5 |
| 15:37:09 | L0 | 60 | OK | 35.5 |
| 15:37:45 | L0 | 120 | OK | 66.0 |

Sum of reported durations: 600.6 seconds (approximately 10 minutes). These are run wall durations including setup, prefill, warmup and file handling, not request latencies. The independent campaign-wide audit output was not yet provided when this record was written. No pilot performance conclusion or main result is claimed.

## 6. Analysis plan

Per run and path compute exact P50/P99, mean total latency and mean state latency. Primary endpoint: paired P50 contrasts, with P99 and mean costs as secondary endpoints. Let L be the relevant run-level statistic.

- Narrowing with separate exchanges: L(B1) − L(B3).
- Narrowing with fused exchange: L(B5) − L(B4).
- Fusion with full retrieval: L(B1) − L(B5).
- Fusion with latest retrieval: L(B3) − L(B4).
- Factorial interaction: [L(B1) − L(B3)] − [L(B5) − L(B4)].
- Priority contrast from a common starting point: [L(B1) − L(B3)] − [L(B1) − L(B5)]. Positive values favour narrowing first in this comparison.
- Placement moderation: each contrast at L1 or L2 minus the corresponding contrast at L0, paired by W and repeat.

Use the repeat as the inferential unit, not individual requests. Use 10,000 paired bootstrap resamples and report all cells; intervals describe this deployment, not a universal physical mechanism or an equivalence guarantee.

## 7. Main execution and preservation

On dash-w1, with the existing virtual environment active and benchmark commit checked out:

```bash
python analysis/factorial.py --results ~/dash-e3-pilot --campaign e3-pilot --repeats 1 --meas 500 --out ~/dash-e3-pilot-analysis
```

Proceed only if the audit reports exactly 12 runs, 24,000 requests and 4,800 lists.

```bash
set -o pipefail
python coordinator.py --block E3 --dataset november2025 --test-start-utc historical-replay --repeats 10 --warm 200 --meas 5000 --campaign e3-main --results ~/dash-e3-main --no-upload 2>&1 | tee ~/dash-logs/e3-main.log
```

After completion:

```bash
python analysis/factorial.py --results ~/dash-e3-main --campaign e3-main --out ~/dash-e3-analysis
```

Expected audit: 120 runs, 2,400,000 requests and 48,000 final lists. Store the raw Parquet, run manifests, environment digests, logs, RTT probes and CSV summaries separately from prior campaigns. Back up and check checksums before stopping the VMs; see the full protocol for commands. E3 intentionally uses local output instead of appending to historical BigQuery tables.

## 8. Interpretation constraints

This factorial extension is motivated by previous E1 results and is not part of the original preregistered plan. It does not prove optimality against pipelining, different client libraries or distributed stores. A nonzero interaction is not evidence of a unique underlying physical cause. K and C are fixed in E3. Varying placement changes deployment conditions, and L0 additionally changes resource sharing. The main campaign results remain pending.
