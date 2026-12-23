# E4: pipelining against Lua fusion

## Question

E3 removed the second exchange with a Lua script. Pipelining is the common alternative. E4 asks
whether it saves about as much, i.e. whether the E3 result belongs to removing the exchange or to Lua.

This is a follow-up designed after E1 and E3 had been analysed. It was not part of the original plan.
Freeze this file and the code before the main run. Nothing here is assumed to come out either way.

| Read | Two exchanges | One exchange, Lua | One exchange, pipeline |
|---|---|---|---|
| Full window | B1 | B5 | **B7** |
| Latest vector | B3 | B4 | **B6** |

B6 and B7 send exactly the two commands of B3 and B1 (the same update script, then `LINDEX 0` or
`LRANGE 0 W-1`), but in one non-transactional pipeline. Payload, list layout, trimming, decoding, model
and inputs are unchanged. All six paths are measured again; do not join E4 with E1 or E3 observations.

Notes for the paper:

- The update stays atomic because it is a script. Update and read together are not: another client could
  run between them. Each stream has one writer here, so the reply still reflects the update.
- `EVALSHA` is queued directly. Queuing a redis-py `Script` object makes every `execute()` send
  `SCRIPT EXISTS` first, which costs a second round trip. `tests/test_pipelining.py` checks that B4-B7
  write to the socket once per request and B1/B3 twice.
- Not tested: `MULTI`/`EXEC`, a pipeline of plain `LPUSH`/`LTRIM`, and batching several requests.

## Fixed design

- Same VMs, zones, software, inputs and frozen model as E3. L0, L1, L2; W = 30, 120; K = 100; C = 1.
- 10 repeats, 200 warm-up and 5,000 measured requests per path, random order of conditions and paths.
- 60 runs, 1,800,000 measured requests, 36,000 final lists.
- The pilot (1 repeat, 500 requests per path) is excluded from the results.
- No extra repeats, windows or exclusions after looking at the results. Keep failed runs. If the campaign
  is interrupted, set the unfinished repeat aside, rerun that repeat in full, and report it.

## Analysis, fixed before the main run

Per run and path: P50 (primary), P99, mean latency, mean state time. Contrasts are paired within a run.

- Primary: B6 - B4 (latest) and B7 - B5 (full). Positive means that Lua fusion is faster.
- Savings from pipelining: B3 - B6 and B1 - B7. Savings from Lua, for comparison: B3 - B4 and B1 - B5.
- Narrowing alone against pipelining alone, both from B1: B7 - B3. Positive means narrowing saves more.
- Interaction: (B1 - B3) - (B7 - B6).

Mean over 10 repeats with a 95% percentile bootstrap interval (10,000 resamples) and the number of
positive repeats, for each placement and W, and averaged over W within each repeat. P99 uses the mean over
repeats, including rare delays. Report every cell. An interval that contains zero is not evidence of
equivalence; describe the size of the difference instead.

## Run

Cloud Shell:

```bash
gcloud compute instances list
gcloud compute instances start dash-w1 dash-redis-a --zone=europe-west2-b
gcloud compute instances start dash-redis-b --zone=europe-west2-c
gcloud compute ssh dash-w1 --zone=europe-west2-b
```

On dash-w1. Use tmux, so that a dropped connection does not stop the campaign
(detach with Ctrl-b d, return with `tmux attach -t e4`):

```bash
tmux new -s e4
cd ~/dash-bound-state
git status --short            # must be empty
git fetch origin fgcs-pipelining-e4
git switch -c fgcs-pipelining-e4 FETCH_HEAD
source ~/venv/bin/activate
cd experiments/fgcs_distributed
mkdir -p ~/dash-logs
set -o pipefail
git rev-parse HEAD | tee ~/dash-e4-code-commit.txt
python verify_inputs.py ~/dash-bound-state ~/data/november2025 november2025 | tee ~/verify_november2025.json
for h in 127.0.0.1 dash-redis-a dash-redis-b; do redis-cli -h $h ping; done
DASH_TEST_REDIS=127.0.0.1:6379 python -m unittest discover -s tests -p "test_pipelining.py"
```

Stop if the verification shows a mismatch, a PING fails or a test fails or is skipped. Then the pilot:

```bash
python coordinator.py --block E4 --dataset november2025 --test-start-utc historical-replay --repeats 1 --warm 200 --meas 500 --campaign e4-pilot --results ~/dash-e4-pilot --no-upload 2>&1 | tee ~/dash-logs/e4-pilot.log
python analysis/pipelining.py --results ~/dash-e4-pilot --campaign e4-pilot --repeats 1 --meas 500 --out ~/dash-e4-pilot-analysis
```

Expected: `Validated 6 runs, 18000 requests, 3600 final lists`. Then the main run:

```bash
python coordinator.py --block E4 --dataset november2025 --test-start-utc historical-replay --repeats 10 --warm 200 --meas 5000 --campaign e4-main --results ~/dash-e4-main --no-upload 2>&1 | tee ~/dash-logs/e4-main.log
python analysis/pipelining.py --results ~/dash-e4-main --campaign e4-main --out ~/dash-e4-analysis
```

Expected: `Validated 60 runs, 1800000 requests, 36000 final lists`.

### If it is interrupted

Say repeat 4 was unfinished. Move its runs away, then continue from that repeat:

```bash
mkdir -p ~/dash-e4-interrupted
mv ~/dash-e4-main/e4-main-november2025-E4-r04-* ~/dash-e4-interrupted/
python coordinator.py --block E4 --dataset november2025 --test-start-utc historical-replay --repeats 10 --first-repeat 4 --warm 200 --meas 5000 --campaign e4-main --results ~/dash-e4-main --no-upload 2>&1 | tee ~/dash-logs/e4-main-resume.log
```

### Back up, then stop the VMs

```bash
cd ~
mkdir -p dash-e4-interrupted
tar -czf dash-e4-main-backup.tar.gz dash-e4-main dash-e4-pilot dash-e4-analysis dash-e4-interrupted dash-e4-code-commit.txt dash-logs
sha256sum dash-e4-main-backup.tar.gz | tee dash-e4-main-backup.tar.gz.sha256
RESULTS_BUCKET="YOUR_RESULTS_BUCKET"   # without gs://
gcloud storage cp dash-e4-main-backup.tar.gz dash-e4-main-backup.tar.gz.sha256 "gs://${RESULTS_BUCKET}/e4-backup/"
```

Leave the VM, then in Cloud Shell:

```bash
gcloud compute instances stop dash-w1 dash-redis-a --zone=europe-west2-b
gcloud compute instances stop dash-redis-b --zone=europe-west2-c
gcloud compute instances list
```
