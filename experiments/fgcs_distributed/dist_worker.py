"""One client process of one run (one experiment x repeat x condition).

Runs every path of the run in the given order. Before each path, all C processes
meet at a barrier so that measured windows overlap. Nothing leaves the VM during
measurement: records stay in memory and are written to local Parquet afterwards.

Latency uses this process's monotonic clock only. Wall-clock completion times are
recorded solely to compute the common active window for throughput.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import contextlib
import glob
import hashlib
import io
import json
import platform
import re
import socket
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import redis

PATHS = ("A", "B1", "B2", "B3", "B4", "B5", "B6", "B7")
ENGINE_NAMES = {"A": "A_ProposedStateful", "B1": "B1_RedisFetch", "B2": "B2_InMemoryRecompute",
                "B3": "B3_LatestFetch", "B4": "B4_FusedLua", "B5": "B5_FusedWindow",
                "B6": "B6_PipelinedLatest", "B7": "B7_PipelinedWindow"}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--repo", required=True, help="dash-bound-state root (frozen core files, checked by verify_inputs.py)")
    a.add_argument("--dataset", required=True, choices=["original75", "november2025"])
    a.add_argument("--data-glob", required=True)
    a.add_argument("--test-start-utc", required=True, help="Verified UTC holdout boundary before 30-row purge, or historical-replay for system-only evaluation")
    a.add_argument("--cache-dir", default=os.path.expanduser("~/data/cache"))
    a.add_argument("--skip-verify-check", action="store_true", help="local testing only")
    a.add_argument("--redis-host", required=True)
    a.add_argument("--redis-port", type=int, default=6379)
    a.add_argument("--run-id", required=True)
    a.add_argument("--experiment", required=True)
    a.add_argument("--placement", required=True)
    a.add_argument("--repeat", type=int, required=True)
    a.add_argument("--W", type=int, required=True)
    a.add_argument("--K", type=int, required=True)
    a.add_argument("--C", type=int, required=True, help="total client processes in this run")
    a.add_argument("--proc-id", type=int, required=True)
    a.add_argument("--vm-layout", required=True)
    a.add_argument("--paths", required=True, help="comma-separated path order, e.g. B3,A,B1,B4,B2")
    a.add_argument("--warm", type=int, required=True, help="warmup requests per path, all processes together")
    a.add_argument("--meas", type=int, required=True, help="measured requests per path, all processes together")
    a.add_argument("--model", default="XGBoost")
    a.add_argument("--out", required=True)
    a.add_argument("--sample-vm", action="store_true", help="this process samples VM metrics")
    a.add_argument("--sample-redis", action="store_true", help="this process samples Redis INFO")
    a.add_argument("--barrier-timeout", type=float, default=300)
    return a.parse_args()


class Sampler:
    """1 s background sampler, outside the timed code path."""

    def __init__(self, fn):
        self.rows, self.fn, self.stop = [], fn, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop.wait(1.0):
            try:
                self.rows.append(self.fn())
            except Exception as ex:  # keep sampling failures visible, never fatal
                self.rows.append({"wall_ns": time.time_ns(), "sampler_error": type(ex).__name__})

    def close(self):
        self.stop.set()
        self.t.join(3)
        return self.rows


def vm_sample():
    ct = psutil.cpu_times_percent(interval=None)
    return {"wall_ns": time.time_ns(), "cpu_pct": psutil.cpu_percent(interval=None),
            "steal_pct": getattr(ct, "steal", float("nan")), "load1": os.getloadavg()[0],
            "procs_running": _procs_running(), "mem_used_bytes": psutil.virtual_memory().used}


def _procs_running():
    try:
        for line in open("/proc/stat"):
            if line.startswith("procs_running"):
                return int(line.split()[1])
    except OSError:
        pass
    return -1


def redis_sample(r):
    i = r.info()
    return {"wall_ns": time.time_ns(), "used_cpu_sys": i.get("used_cpu_sys"), "used_cpu_user": i.get("used_cpu_user"),
            "used_cpu_sys_main_thread": i.get("used_cpu_sys_main_thread"),
            "used_cpu_user_main_thread": i.get("used_cpu_user_main_thread"),
            "used_memory": i.get("used_memory"), "connected_clients": i.get("connected_clients"),
            "instantaneous_ops_per_sec": i.get("instantaneous_ops_per_sec")}


def barrier(ctl, key, n, timeout):
    """Counter barrier on Redis; runs before the measured window, never inside it."""
    ctl.incr(key)
    ctl.expire(key, 86400)
    t0 = time.time()
    while int(ctl.get(key) or 0) < n:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"barrier {key}: {ctl.get(key)}/{n}")
        time.sleep(0.002)


def schedule(K, W, warm, meas, n_rows):
    """Original DASH schedule (run_replication.schedule): round-robin over K streams.
    Independent of C, so every stream gets the same vectors in the same order."""
    per = int(np.ceil((warm + meas) / K))
    L = 120 + per
    if K * L > n_rows:
        raise SystemExit(f"not enough rows: need {K * L}, have {n_rows}")
    offs = [j * L for j in range(K)]
    rr = [(j, 120 + i) for i in range(per) for j in range(K)][: warm + meas]
    return offs, L, rr


def main():
    a = parse()
    requested = a.paths.split(",")
    if len(set(requested)) != len(requested) or not set(requested).issubset(PATHS):
        raise SystemExit("invalid or duplicate paths")
    if a.experiment == "E3" and (set(requested) != {"B1", "B3", "B4", "B5"} or a.C != 1 or a.K != 100 or a.W not in (10, 30, 60, 120) or a.model != "XGBoost" or a.dataset != "november2025" or a.test_start_utc != "historical-replay" or a.skip_verify_check):
        raise SystemExit("E3 requires the frozen four-path historical replay protocol")
    if a.experiment == "E4" and (set(requested) != {"B1", "B3", "B4", "B5", "B6", "B7"} or a.C != 1 or a.K != 100 or a.W not in (30, 120) or a.model != "XGBoost" or a.dataset != "november2025" or a.test_start_utc != "historical-replay" or a.skip_verify_check):
        raise SystemExit("E4 requires the frozen six-path historical replay protocol")
    sys.path.insert(0, a.repo)
    import torch  # noqa: E402  (imported by models; pin threads before loading)

    torch.set_num_threads(1)
    import config as cfg  # noqa: E402
    from engine import InMemoryRecomputeEngine, ProposedStatefulEngine, RedisFetchBaselineEngine  # noqa: E402
    from models import load_dash_harness  # noqa: E402

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from engines_ext import (FusedLuaEngine, FusedWindowEngine, LatestFetchEngine,  # noqa: E402
                             PipelinedLatestEngine, PipelinedWindowEngine)  # noqa: E402

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.run_id}__p{a.proc_id:02d}"
    host = socket.gethostname()

    # ---- data (identical array for every process and every C) ----
    vf = Path(os.path.expanduser(f"~/verify_{a.dataset}.json"))
    if not a.skip_verify_check:
        v = json.loads(vf.read_text()) if vf.is_file() else {"error": f"missing {vf}"}
        if v.get("error") or v.get("n_data_mismatch") or v.get("unexpected_files") or v.get("artefact_mismatch") \
                or v.get("frozen_code_mismatch"):
            raise SystemExit(f"input verification for {a.dataset} did not pass: {vf}")
    files = sorted(glob.glob(a.data_glob), key=lambda f: int(re.findall(r"flush_(\d+)", f)[0]))
    if not files:
        raise SystemExit("no input files")
    X = load_features(files, cfg.FEATURE_COLS, a.dataset, a.cache_dir, a.test_start_utc)
    offs, L, rr = schedule(a.K, a.W, a.warm, a.meas, len(X))
    streams = [X[o:o + L] for o in offs]
    mine = [s for s in range(a.K) if s % a.C == a.proc_id]
    my_rr = [(seq, j, t) for seq, (j, t) in enumerate(rr) if j % a.C == a.proc_id]

    # ---- model (frozen artefacts, single-threaded) ----
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        h = load_dash_harness(a.model)
    h.lookback_w = a.W
    for nm in ("s1", "s2"):
        m = getattr(h, nm)
        if hasattr(m, "get_booster"):
            m.set_params(n_jobs=1)
            m.get_booster().set_param({"nthread": 1})
        elif hasattr(m, "n_jobs"):
            m.n_jobs = 1

    r = redis.Redis(host=a.redis_host, port=a.redis_port, socket_timeout=5, socket_connect_timeout=5)
    ctl = redis.Redis(host=a.redis_host, port=a.redis_port, socket_timeout=30)
    r.ping()
    pfx = f"dd:{a.run_id}:"

    vm_s = Sampler(vm_sample) if a.sample_vm else None
    rd_s = Sampler(lambda: redis_sample(ctl)) if a.sample_redis else None

    rows, finals, path_marks = [], [], []
    try:
        for pi, path in enumerate(a.paths.split(",")):
            assert path in PATHS, path
            sym = lambda j: f"{pfx}{path}:s{j:04d}"  # noqa: E731
            if path == "B2":
                engs = {j: InMemoryRecomputeEngine(h, streams[j]) for j in mine}
                tick = lambda j, t: engs[j].process_tick(t)  # noqa: E731
            else:
                cls = {"A": ProposedStatefulEngine, "B1": RedisFetchBaselineEngine,
                       "B3": LatestFetchEngine, "B4": FusedLuaEngine, "B5": FusedWindowEngine,
                       "B6": PipelinedLatestEngine, "B7": PipelinedWindowEngine}[path]
                e = cls(h, r)
                tick = lambda j, t: e.process_tick(sym(j), streams[j][t])  # noqa: E731

            for j in mine:  # prefill W entries per owned stream
                for t in range(120 - a.W, 120):
                    tick(j, t)
            for seq, j, t in my_rr:  # warmup: global sequence < warm
                if seq < a.warm:
                    tick(j, t)

            barrier(ctl, f"ctl:{a.run_id}:{path}:ready", a.C, a.barrier_timeout)
            start_wall = time.time_ns()
            for seq, j, t in my_rr:
                if seq < a.warm:
                    continue
                t0 = time.perf_counter_ns()
                ok, err, o = True, "", {}
                try:
                    o = tick(j, t)
                except Exception as ex:
                    ok, err = False, type(ex).__name__
                t1 = time.perf_counter_ns()
                rows.append((path, pi, j, seq - a.warm, int(offs[j] + t), t1 - t0,
                             int(o["A_ms"] * 1e6) if ok else None,
                             int((o["B1_ms"] + o["B2_ms"]) * 1e6) if ok else None,
                             time.time_ns(), o.get("yhat") if ok else None,
                             o.get("stage2_fired") if ok else None, ok, err))
            end_wall = time.time_ns()
            path_marks.append({"path": path, "path_order": pi, "start_wall_ns": start_wall, "end_wall_ns": end_wall})
            barrier(ctl, f"ctl:{a.run_id}:{path}:done", a.C, a.barrier_timeout)

            if path != "B2":  # correctness: final list per owned stream, then clean own keys
                for j in mine:
                    k = f"dash:state:{sym(j)}"
                    lst = r.lrange(k, 0, -1)
                    # independent reference: last W processed vectors of this stream, newest first
                    seen = list(range(120 - a.W, 120)) + [t for seq, jj, t in my_rr if jj == j]
                    ref = b"".join(np.ascontiguousarray(streams[j][t], dtype=np.float32).tobytes() for t in reversed(seen[-a.W:]))
                    got = b"".join(lst)
                    finals.append({"path": path, "stream": j, "list_len": len(lst),
                                   "list_sha256": hashlib.sha256(got).hexdigest(),
                                   "ref_sha256": hashlib.sha256(ref).hexdigest(), "ref_match": bool(got == ref)})
                    r.delete(k)
        # all processes must finish reading their final lists before anyone sweeps leftovers
        barrier(ctl, f"ctl:{a.run_id}:final", a.C, a.barrier_timeout)
    finally:
        vm_rows = vm_s.close() if vm_s else []
        rd_rows = rd_s.close() if rd_s else []
        left = list(r.scan_iter(f"dash:state:{pfx}*"))
        if left and a.proc_id == 0:
            r.delete(*left)

    # ---- write after measurement ----
    meta = {"run_id": a.run_id, "dataset": a.dataset, "experiment": a.experiment, "placement": a.placement, "repeat": a.repeat,
            "W": a.W, "K": a.K, "C": a.C, "vm_layout": a.vm_layout, "proc_id": a.proc_id, "vm": host}
    req = pd.DataFrame(rows, columns=["path", "path_order", "stream", "seq", "input_row", "t_total_ns",
                                      "t_state_ns", "t_infer_ns", "wall_end_ns", "prediction",
                                      "stage2_fired", "ok", "error"])
    req["path"] = req["path"].map(ENGINE_NAMES)
    for k, v in meta.items():
        req[k] = v
    req.to_parquet(out / f"requests__{tag}.parquet", index=False)

    def frame(recs, name):
        d = pd.DataFrame(recs)
        for k, v in meta.items():
            d[k] = v
        d.to_parquet(out / f"{name}__{tag}.parquet", index=False)

    frame(finals, "finals")
    frame(path_marks, "marks")
    if vm_rows:
        frame(vm_rows, "vm_metrics")
    if rd_rows:
        frame(rd_rows, "redis_metrics")

    import importlib.metadata as md
    env = dict(meta, python=platform.python_version(), platform=platform.platform(), vcpu=os.cpu_count(),
               cpu_model=_cpu_model(), redis_server=ctl.info("server").get("redis_version"),
               packages={p: _ver(md, p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "redis")},
               input_files=len(files), test_start_utc=a.test_start_utc, purge_rows=0 if a.test_start_utc == "historical-replay" else 30,
               input_array_sha256=hashlib.sha256(X.tobytes()).hexdigest(),
               artefact_sha256={n: sha_file(os.path.join(a.repo, n)) for n in
                                ("s1_xgb_H30_a2_L94.json", "s2_xgb_H30_a2_L94.json", "scaler_H30_a2_L94.pkl",
                                 "thresholds_H30_a2_L94.json")},
               code_sha256={n: sha_file(Path(__file__).resolve().parent / n) for n in ("dist_worker.py", "engines_ext.py")}
               | {n: sha_file(os.path.join(a.repo, n)) for n in ("engine.py", "models.py", "config.py", "redis_state.py")},
               owned_streams=len(mine), measured_requests=len(req), errors=int((~req["ok"]).sum()))
    (out / f"env__{tag}.json").write_text(json.dumps(env, indent=1))
    expected = sum(1 for seq, _, _ in my_rr if seq >= a.warm) * len(a.paths.split(","))
    bad_ref = sum(1 for f in finals if not f["ref_match"])
    print(json.dumps({"tag": tag, "rows": len(req), "expected_rows": expected, "errors": env["errors"], "ref_mismatch": bad_ref}))
    if env["errors"] or len(req) != expected or bad_ref:
        sys.exit(3)  # run is failed/incomplete; results stay on disk for inspection


def load_features(files, cols, dataset, cache_dir, test_start_utc):
    """Historical replay uses all cleaned rows; verified holdout applies a 30-row purge.
    Never infer the training cutoff from the replay dataset size."""
    historical = test_start_utc == "historical-replay"
    cutoff = None if historical else pd.Timestamp(test_start_utc)
    if not historical:
        if cutoff.tzinfo is None:
            raise ValueError("test-start-utc must include a timezone")
        cutoff = cutoff.tz_convert("UTC")
    key = hashlib.sha256(json.dumps([[(os.path.basename(f), sha_file(f)) for f in files],
                                     str(cutoff), cols, 0 if historical else 30, "replay-v3-keepdup"]).encode()).hexdigest()
    cache = Path(cache_dir) / f"{dataset}_{key}.npy"
    if cache.is_file():
        X = np.load(cache, allow_pickle=False)
        if X.ndim != 2 or X.shape[1] != len(cols) or not np.isfinite(X).all():
            raise ValueError("invalid cached workload")
        return X
    df = pd.concat([pd.read_parquet(f, columns=["sec", *cols]) for f in files], ignore_index=True)
    df["sec"] = pd.to_datetime(df["sec"], utc=True, errors="raise")
    if df["sec"].isna().any():
        raise ValueError("missing timestamp")
    df = df.sort_values("sec", kind="stable").drop_duplicates()
    # Same-second rows with different values are distinct aggregation chunks (present in the original 75-file
    # input too, kept there in file order). They are kept as consecutive ticks; stable sort preserves their order.
    n_dup_sec = int(df["sec"].duplicated().sum())
    if n_dup_sec:
        print(f"note: {n_dup_sec} rows share a timestamp with an earlier row (kept, file order)", file=sys.stderr)
    heldout = df if historical else df.loc[df["sec"] >= cutoff].iloc[30:]
    X = np.ascontiguousarray(heldout[cols].to_numpy(np.float32))
    if not len(X) or not np.isfinite(X).all():
        raise ValueError("empty or non-finite replay workload")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, X)
    os.replace(tmp, cache)
    return X


def _cpu_model():
    try:
        return open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t")
    except Exception:
        return platform.processor()


def _ver(md, p):
    try:
        return md.version(p)
    except Exception:
        return None


if __name__ == "__main__":
    main()
