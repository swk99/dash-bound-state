"""Runs one experiment block (E1, E2a or E2b) across the worker VMs, from worker VM 1.

Per repeat: conditions in a pre-randomised order, path order randomised per run,
one run at a time. Processes start over SSH; Redis barriers align the measured
windows. Results are copied back after each run and loaded to BigQuery after each
repeat, while no run is active.

Usage (on dash-w1, inside tmux, from experiments/fgcs_distributed):
  python3 coordinator.py --block E1 --repeats 10 --bucket gs://BUCKET --bq-dataset PROJECT:dash_dist [--dataset november2025]
  python3 coordinator.py --block E2a --repeats 10 --meas 20000 ...
Add --dry-run to print the plan only. Add --no-upload to keep results local.
"""
import argparse
import itertools
import json
import pandas as pd
import os
import shlex
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PATHS = ["A", "B1", "B2", "B3", "B4"]
WORKERS = ["dash-w1", "dash-w2", "dash-w3"]
REDIS = {pl: os.environ.get(f"DASH_REDIS_{pl}", h)  # override for testing
         for pl, h in {"L0": "127.0.0.1", "L1": "dash-redis-a", "L2": "dash-redis-b"}.items()}
REPO = "~/dash-bound-state"
REMOTE_DIR = f"{REPO}/experiments/fgcs_distributed"
DATA = {d: f'"$HOME/data/{d}/flush_*.parquet"' for d in ("original75", "november2025")}  # * stays for glob()
SEED = 20261221


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--block", choices=["E1", "E2a", "E2b"], required=True)
    a.add_argument("--dataset", choices=["original75", "november2025"], default="original75")
    a.add_argument("--test-start-utc", required=True, help="Verified UTC holdout boundary before 30-row purge, or historical-replay for system-only evaluation")
    a.add_argument("--repeats", type=int, default=10)
    a.add_argument("--first-repeat", type=int, default=0, help="resume from this repeat")
    a.add_argument("--warm", type=int, default=200)
    a.add_argument("--meas", type=int, default=None, help="default 5000 (E1) / 20000 (E2)")
    a.add_argument("--bucket", default="")
    a.add_argument("--bq-dataset", default="", help="PROJECT:dash_dist")
    a.add_argument("--results", default=str(Path.home() / "results"))
    a.add_argument("--campaign", default=datetime.now(timezone.utc).strftime("c%Y%m%d"))
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--no-upload", action="store_true")
    return a.parse_args()


def conditions(block, repeat):
    """List of dicts: placement, W, K, C, layout {vm: n_procs}, layout label."""
    rng = np.random.default_rng([SEED, repeat, ["E1", "E2a", "E2b"].index(block)])
    out = []
    if block == "E1":
        for pl, W, K in itertools.product(["L0", "L1", "L2"], [10, 30, 60, 120], [1, 100]):
            out.append(dict(placement=pl, W=W, K=K, C=1, layout={"dash-w1": 1}))
    elif block == "E2a":
        rot = repeat % 3  # rotate which VMs carry the processes at low C
        vms = WORKERS[rot:] + WORKERS[:rot]
        for C in (1, 2, 4, 6):
            counts = {1: [1, 0, 0], 2: [1, 1, 0], 4: [2, 1, 1], 6: [2, 2, 2]}[C]
            out.append(dict(placement="L1", W=30, K=100, C=C,
                            layout={v: n for v, n in zip(vms, counts) if n}))
    else:  # E2b: same C, spread over 1 or 2 VMs
        rot = repeat % 3
        vms = WORKERS[rot:] + WORKERS[:rot]
        out.append(dict(placement="L1", W=30, K=100, C=2, layout={vms[0]: 2}))
        out.append(dict(placement="L1", W=30, K=100, C=2, layout={vms[0]: 1, vms[1]: 1}))
    for c in out:
        c["vm_layout"] = "+".join(f"{v.split('-')[-1]}x{n}" for v, n in c["layout"].items())
    order = rng.permutation(len(out))
    return [out[i] for i in order], rng


def run_cmd(vm, cmd):
    """Run locally on dash-w1, otherwise over SSH (key set up by gcp/setup.sh)."""
    if vm == WORKERS[0]:
        return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return subprocess.run(["ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", vm, cmd],
                          capture_output=True, text=True)


def launch_run(a, block, repeat, cond, paths, meas):
    run_id = f"{a.campaign}-{a.dataset}-{block}-r{repeat:02d}-{uuid.uuid4().hex[:8]}"
    redis_host = REDIS[cond["placement"]]
    out_remote = f"~/runs/{run_id}"
    jobs, pid = [], 0
    for vm, n in cond["layout"].items():
        for local_i in range(n):
            flags = []
            if local_i == 0:
                flags.append("--sample-vm")
            if pid == 0:
                flags.append("--sample-redis")
            cmd = (f"cd {REMOTE_DIR} && ~/venv/bin/python dist_worker.py --repo {REPO} --dataset {a.dataset} --data-glob {DATA[a.dataset]} "
                   f"--test-start-utc {shlex.quote(a.test_start_utc)} --redis-host {redis_host} --run-id {run_id} --experiment {block} "
                   f"--placement {cond['placement']} --repeat {repeat} --W {cond['W']} --K {cond['K']} "
                   f"--C {cond['C']} --proc-id {pid} --vm-layout {cond['vm_layout']} --paths {','.join(paths)} "
                   f"--warm {a.warm} --meas {meas} --out {out_remote} {' '.join(flags)}")
            jobs.append((vm, pid, cmd))
            pid += 1
    t0 = time.time()
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(lambda j: (j[0], j[1], run_cmd(j[0], j[2])), jobs))
    status = "ok" if all(r.returncode == 0 for _, _, r in res) else "failed"
    local = Path(a.results) / run_id
    local.mkdir(parents=True, exist_ok=True)
    for vm in cond["layout"]:  # copy results back (after measurement)
        if vm == WORKERS[0]:
            subprocess.run(["bash", "-lc", f"cp {out_remote}/* {local}/ 2>/dev/null"])
        else:
            subprocess.run(["scp", "-q", "-o", "StrictHostKeyChecking=no", f"{vm}:{out_remote}/*", str(local)])
    if status == "ok":  # verify collected records: row count, request errors, reference-window match
        try:
            rq = pd.concat([pd.read_parquet(f) for f in local.glob("requests__*.parquet")])
            fn = pd.concat([pd.read_parquet(f) for f in local.glob("finals__*.parquet")])
            if len(rq) != meas * len(paths) or int((~rq["ok"]).sum()) or not bool(fn["ref_match"].all()):
                status = "incomplete" if len(rq) != meas * len(paths) else "failed"
        except Exception:
            status = "incomplete"
    rec = dict(run_id=run_id, campaign=a.campaign, dataset=a.dataset, test_start_utc=a.test_start_utc, experiment=block, repeat=repeat, placement=cond["placement"],
               W=cond["W"], K=cond["K"], C=cond["C"], vm_layout=cond["vm_layout"], path_order=">".join(paths),
               warm=a.warm, meas_per_path=meas, expected_rows=meas * len(paths), status=status,
               wall_s=round(time.time() - t0, 1), start_utc=datetime.fromtimestamp(t0, timezone.utc).isoformat(),
               errors=json.dumps([{"vm": v, "proc": p, "rc": r.returncode, "stderr": r.stderr[-2000:]}
                                  for v, p, r in res if r.returncode != 0]))
    (local / "run.json").write_text(json.dumps(rec))
    print(f"[{rec['start_utc']}] {run_id} {cond['placement']} W={cond['W']} K={cond['K']} C={cond['C']} "
          f"{cond['vm_layout']} {status} {rec['wall_s']}s", flush=True)
    return rec


def main():
    a = parse()
    meas = a.meas or (5000 if a.block == "E1" else 20000)
    if a.block == "E1" and not a.dry_run:
        print("E1 needs dash-redis-a and dash-redis-b running and a local redis on dash-w1 (L0).")
    for rep in range(a.first_repeat, a.repeats):
        conds, rng = conditions(a.block, rep)
        runs = []
        for c in conds:
            paths = list(rng.permutation(PATHS))
            if a.dry_run:
                print(rep, c["placement"], c["W"], c["K"], c["C"], c["vm_layout"], ">".join(paths))
                continue
            runs.append(launch_run(a, a.block, rep, c, paths, meas))
        if a.dry_run or a.no_upload:
            continue
        rc = subprocess.run([sys.executable, str(HERE / "upload_bq.py"), "--bucket", a.bucket, "--dataset", a.bq_dataset,
                             "--runs"] + [Path(a.results, r["run_id"]).as_posix() for r in runs])
        if rc.returncode != 0:
            print(f"upload for repeat {rep} reported a problem; results kept in {a.results}", flush=True)


if __name__ == "__main__":
    main()
