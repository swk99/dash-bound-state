# FGCS distributed experiment (GCP)

Multi-node DASH experiments (E1 placement, E2a concurrency, E2b same-concurrency placement).
Paths A/B1/B2 reuse the frozen `engine.py`; B3/B4 live in `engines_ext.py`.
Datasets: `original75` (default) and `november2025` (`--dataset`). Plan: `DASH_distributed_experiment_plan.md`.

## Run (Cloud Shell, from this directory)
    bash gcp/setup_e1.sh                      # bucket, BQ dataset, Redis VMs, w1
    # on w1: both ~/verify_*.json must have empty mismatch lists
    python3 coordinator.py --block E1 --dataset november2025 --test-start-utc <UTC, after verification> --test-start-utc "$TEST_START_UTC" --bq-dataset dash_dist
    bash gcp/switch_to_e2.sh
    python3 coordinator.py --block E2a ...    # then E2b
    bash gcp/teardown.sh
Analysis: `sql/*.sql`, `analysis/bootstrap.py`. Tests: `python3 tests/test_engines_ext.py`.
Data must be at `gs://dash-fgcs-dataset-2026/btcusdt_2` for november2025.

## Required holdout boundary
Set TEST_START_UTC to the independently verified first timestamp of the original held-out interval (before the 30-row purge), including UTC offset. Do not guess from file count or choose after seeing results. The worker sorts timestamps, removes identical duplicate rows, rejects conflicting timestamps, and purges the first 30 held-out rows. All W values use the same measured indices with a 120-entry reserved prefix. Pass the same boundary to E1/E2a/E2b for a given dataset. Existing historical replay results are not automatically equivalent to this holdout. London (europe-west2) is the deployment region. Pilot and integration tests remain required.

`--test-start-utc` has no default: the original training boundary is not recorded in the repo (see plan, Revision 2026-12-21).
Region: europe-west2; override zones with `ZONE_A=... ZONE_B=... bash gcp/setup_e1.sh`.


## Historical replay protocol amendment (2026-12-21)

For system-only evaluation, explicitly pass `--dataset november2025 --test-start-utc historical-replay`. This reserved literal selects all chronologically sorted, exact-row-deduplicated feature rows, with no holdout cutoff or purge. Same-second distinct rows remain in stable order. It is not a timestamp and does not establish out-of-sample prediction validity. Frozen models, scaler, thresholds, and engines are unchanged. The original timestamp mode remains available only for independently verified pre-purge boundaries. The original75 snapshot has 74,855 raw rows, whereas test_metrics.py requests 230,000 btcusdt_1 rows; their equivalence and actual training invocation are unverified. November2025 contains 2,437,999 raw rows from November 2025 and is a historical system workload, not a verified future test set. Use identical replay mode and dataset across pilot and main comparisons; do not mix modes in analysis. Pilot: `python coordinator.py --block E1 --dataset november2025 --test-start-utc historical-replay --repeats 1 --warm 200 --meas 500 --campaign e1-pilot-replay-20261221 --no-upload`. This amendment supersedes conflicting holdout-only instructions for system-only experiments.

## E3 factorial extension (separate campaign)

See [E3_FACTORIAL.md](E3_FACTORIAL.md) for the fixed design, B5, paired
interaction/priority contrasts, correctness checks, pilot/main commands, and
backup procedure. Existing E1/E2 path sets and schedules are unchanged.
