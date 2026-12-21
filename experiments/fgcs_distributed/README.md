# FGCS distributed experiment (GCP)

Multi-node DASH experiments (E1 placement, E2a concurrency, E2b same-concurrency placement).
Paths A/B1/B2 reuse the frozen `engine.py`; B3/B4 live in `engines_ext.py`.
Datasets: `original75` (default) and `november2025` (`--dataset`). Plan: `DASH_distributed_experiment_plan.md`.

## Run (Cloud Shell, from this directory)
    bash gcp/setup_e1.sh                      # bucket, BQ dataset, Redis VMs, w1
    # on w1: both ~/verify_*.json must have empty mismatch lists
    python3 coordinator.py --block E1 --dataset november2025 --bq-dataset dash_dist
    bash gcp/switch_to_e2.sh
    python3 coordinator.py --block E2a ...    # then E2b
    bash gcp/teardown.sh
Analysis: `sql/*.sql`, `analysis/bootstrap.py`. Tests: `python3 tests/test_engines_ext.py`.
Data must be at `gs://dash-fgcs-dataset-2026/btcusdt_2` for november2025.
