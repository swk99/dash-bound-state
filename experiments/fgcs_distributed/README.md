# DASH distributed experiment — initial implementation
Copy this directory into the root of dash-bound-state as experiments/fgcs_distributed. Run from the repository root with PYTHONPATH=$PWD. Existing model artifacts and engine.py are required. Install compatible numpy, pandas, pyarrow, redis, joblib, torch, xgboost and scikit-learn versions from the original training environment. Do not silently substitute missing model artifacts.

## Prepare
```bash
gcloud storage rsync --recursive gs://dash-fgcs-dataset-2026/btcusdt_2/ /tmp/dash-data
export PYTHONPATH=$PWD
python experiments/fgcs_distributed/prepare.py /tmp/dash-data --train-fraction ORIGINAL_TRAIN_FRACTION --output workload.npz
```
Replace ORIGINAL_TRAIN_FRACTION with the original verified chronological split; the script does not guess it. Confirm the saved model's training interval precedes the test interval. The workload uses already-computed features; scaling remains inside the original wrapper. Gaps are reported, not filled. All rows must be finite and timestamps unique.

## Local smoke test (Redis must already be running)
```bash
for path in A B1 B2 B3 B4; do
 python experiments/fgcs_distributed/worker.py --run smoke-$path --path $path --host 127.0.0.1 --workload workload.npz --output out --k 1 --meas 500
 done
python experiments/fgcs_distributed/check.py out smoke
python experiments/fgcs_distributed/plan.py --pilot > pilot.jsonl
python experiments/fgcs_distributed/plan.py > main.jsonl
```
For distributed execution, copy identical repo revision and workload to every worker; launch C processes concurrently with distinct ranks 0..C-1, same unique run ID and Redis private IP. Each process owns streams j mod C. L0 uses loopback. Never reuse run IDs. Keep Redis inaccessible from the public internet. E2a requires all workers in the Redis zone; E1 L2 requires a worker in a different zone. B2 uses Redis only for out-of-band synchronization, not timed requests.

## Limitations
Initial code, syntax checked only; not yet integration tested with actual artifacts or Redis. No automated VM provisioning, SSH coordinator, resource metrics, RTT sampling, GCS/BigQuery ingestion, or bootstrap analysis yet. The plan is a manifest, not an orchestrator. Wall timestamps across machines require verified clock synchronization before common-window throughput analysis. Failed updates invalidate final state; do not treat failed runs as valid latency samples. Verify original split and model provenance before publication. Pilot settings are provisional. E2 worker rotation is not implemented. No cloud resources are created by these scripts.
