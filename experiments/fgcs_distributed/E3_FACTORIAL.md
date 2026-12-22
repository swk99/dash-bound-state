# E3: bounded-state retrieval × exchange-fusion factorial extension

## Scope and hypotheses

This is a **new campaign**, not a replacement for E1/E2a/E2b (archived at commit
`56de21a`). It is motivated by the earlier observations; it is not a
pre-registered part of the original study. Register/freeze this protocol before
examining E3 measurements. No new model, feature, accuracy, scheduling algorithm
or theoretical performance bound is claimed.

| Retrieval | Separate update and read | Fused update and read |
|---|---|---|
| Full window | B1: existing LPUSH/LTRIM then LRANGE | B5: same update and LRANGE in one Lua call |
| Latest vector | B3: existing LPUSH/LTRIM then LINDEX 0 | B4: existing fused update and LINDEX 0 |

B5 decodes and stacks all W entries in oldest-to-newest order exactly as B1
does, then infers on the final row. All four paths keep the same per-stream
vector payload bound (24KW bytes; not a bound on Redis process memory).
The same historical replay, feature order, frozen artefacts and non-sequence
XGBoost inference apply. B1/B3/B4 are unchanged. A and B2 are not cells in this
factorial and retain their previous roles in E1/E2. Fusion is a change in command
organisation, not a pure RTT intervention; server processing and client
handling are included.

## Fixed design

- London (europe-west2): w1 and Redis-a in europe-west2-b, Redis-b in
  europe-west2-c. L0 loopback, L1 same-zone, L2 cross-zone. Reuse the existing
  three E1 VMs if they are stopped, not deleted. Record actual CPU model, zones,
  software, Redis config and model/input/code digests; do not silently substitute
  another platform.
- C=1, K=100, W=10/30/60/120, 10 repeats, 200 warmup requests per path,
  5,000 measured requests per path, randomized condition and path order.
- 120 runs, 480 run-path cells, 2,400,000 measured requests, 48,000 final lists.
- The existing schedule reserves 120 rows for prefill and is fixed across W.
  The pilot (one repeat, 500 measured per path) is separate and excluded.
- Do not add repeats or select windows based on the direction of the results.
  Retain failed manifests and raw outputs. Restart a failed campaign under a new
  identifier (or resume at the next complete repeat only if all earlier repeats
  are intact). Do not join original E1 observations to new B5 observations.

## Analysis (pre-specify before running)

Per run and path report exact P50/P99 total latency, mean total and mean state
latency. Primary endpoint: paired P50 contrasts; P99 and means are secondary.
Let L denote the chosen run-level statistic in ms.

- Narrowing with separate exchanges: L(B1)-L(B3).
- Narrowing with fused exchange: L(B5)-L(B4).
- Fusion with full retrieval: L(B1)-L(B5).
- Fusion with latest retrieval: L(B3)-L(B4).
- Interaction: [L(B1)-L(B3)]-[L(B5)-L(B4)]. Zero implies additive effects on
  that statistic; a nonzero value indicates effect modification, not a pure
  physical mechanism.
- Priority contrast: [L(B1)-L(B3)]-[L(B1)-L(B5)]. Positive means narrowing
  alone saves more than fusion alone from the **same B1 starting point**.
- Placement moderation: each paired contrast at L1/L2 minus that at L0, at the
  same W and repeat.
- Combined savings: L(B1)-L(B4).

Report all W and placements regardless of sign. Use repeat-level paired
percentile bootstrap (10,000 resamples, fixed seed) and counts of positive
repeats. Intervals are descriptive conditional on the deployment and small
sample; no claim of universal threshold, independent requests, statistical
equivalence or confirmed physical mechanism. Keep the mean of repeat P99s,
including rare delays. Do not change aggregation after seeing results.

Strict validation rejects missing, duplicated or failed conditions; unequal
input rows, stream IDs, predictions or gate decisions; invalid timing;
incomplete/unequal final windows; changed artefact, input, code or package
hashes. The local audit is authoritative. E3 is intentionally not appended to
old BigQuery tables; archive its raw Parquet and manifest files separately.

## Run (existing stopped VMs, Cloud Shell)

Check the instance list first. If any were deleted, stop and provision the
equivalent E1 topology separately; do not use teardown or silently alter zones.

```bash
gcloud compute instances list
gcloud compute instances start dash-w1 dash-redis-a --zone=europe-west2-b
gcloud compute instances start dash-redis-b --zone=europe-west2-c
gcloud compute ssh dash-w1 --zone=europe-west2-b
```

On dash-w1 (not Cloud Shell), check a clean checkout before changing branches:

```bash
cd ~/dash-bound-state
git status --short
git fetch origin fgcs-factorial-e3
git switch -c fgcs-factorial-e3 FETCH_HEAD
git log -1 --oneline
source ~/venv/bin/activate
cd experiments/fgcs_distributed
cat ~/verify_november2025.json
redis-cli -h 127.0.0.1 ping
redis-cli -h dash-redis-a ping
redis-cli -h dash-redis-b ping
python -m unittest discover -s tests -p test_factorial.py
```

If any verification fails, stop before running. Record RTT probes separately
with existing rtt_probe.py and record the version and topology. For the
optional engine integration tests use a separate test environment with
fakeredis[lua] and the existing project dependencies; do not change the
benchmark environment's dependency lock.

Pilot and main run commands (use tmux and a unique date suffix):

```bash
mkdir -p ~/dash-logs
set -o pipefail
python coordinator.py --block E3 --dataset november2025 --test-start-utc historical-replay --repeats 1 --warm 200 --meas 500 --campaign e3-pilot --results ~/dash-e3-pilot --no-upload 2>&1 | tee ~/dash-logs/e3-pilot.log
python analysis/factorial.py --results ~/dash-e3-pilot --campaign e3-pilot --repeats 1 --meas 500 --out ~/dash-e3-pilot-analysis
```

Only after validating the pilot and freezing the main protocol:

```bash
python coordinator.py --block E3 --dataset november2025 --test-start-utc historical-replay --repeats 10 --warm 200 --meas 5000 --campaign e3-main --results ~/dash-e3-main --no-upload 2>&1 | tee ~/dash-logs/e3-main.log
python analysis/factorial.py --results ~/dash-e3-main --campaign e3-main --out ~/dash-e3-analysis
```

Do not reuse campaign names or existing output directories for a new attempt.
After successful checks, preserve raw data, analysis, logs, environment metadata,
RTT files and exact commit hash. Example (on w1, outside measurement):

```bash
git rev-parse HEAD > ~/dash-e3-code-commit.txt
tar -czf ~/dash-e3-main-backup.tar.gz -C "$HOME" dash-e3-main dash-e3-analysis dash-e3-code-commit.txt dash-logs/e3-main.log
sha256sum ~/dash-e3-main-backup.tar.gz > ~/dash-e3-main-backup.tar.gz.sha256
# Replace with your own existing results bucket (without gs://).
RESULTS_BUCKET="YOUR_RESULTS_BUCKET"
gcloud storage cp ~/dash-e3-main-backup.tar.gz ~/dash-e3-main-backup.tar.gz.sha256 "gs://${RESULTS_BUCKET}/e3-backup/"
gcloud storage ls -l "gs://${RESULTS_BUCKET}/e3-backup/"
```

Verify backup contents and checksums after download. Exit to Cloud Shell, then
stop the three E3 VMs to stop compute charges (persistent disk/storage may
still be billed):

```bash
gcloud compute instances stop dash-w1 dash-redis-a --zone=europe-west2-b
gcloud compute instances stop dash-redis-b --zone=europe-west2-c
gcloud compute instances list
```
