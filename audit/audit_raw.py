"""Step 1 of 2: read every raw record of E1-E4, check integrity, write one row per run and path.

Usage: python audit_raw.py E12_DIR E3_MAIN_DIR E4_MAIN_DIR OUT_DIR
Each input directory holds one folder per run (run.json plus Parquet files). Inputs are only read.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SHORT = lambda s: s.str.split("_").str[0]
PATHS = {"E1": "A B1 B2 B3 B4", "E2a": "A B1 B2 B3 B4", "E2b": "A B1 B2 B3 B4", "E3": "B1 B3 B4 B5", "E4": "B1 B3 B4 B5 B6 B7"}
PER_PATH = {"E1": 5000, "E2a": 20000, "E2b": 20000, "E3": 5000, "E4": 5000}


def one(folder):
    m = json.loads((folder / "run.json").read_text())
    ex, bad = m["experiment"], []

    def need(ok, what):
        if not bool(ok):
            bad.append(what)

    def load(kind):
        files = sorted(folder.glob(kind + "__*.parquet"))
        # Records are written per process; resource samples once per worker VM (vm) and once per run (Redis).
        if kind in ("requests", "finals", "marks"):
            need(len(files) == m["C"], f"{kind}: {len(files)} files for C={m['C']}")
        need(len(files) >= 1, f"{kind}: no file")
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    q, f, marks, red, vm = (load(k) for k in ["requests", "finals", "marks", "redis_metrics", "vm_metrics"])
    q["P"], f["P"], marks["P"] = SHORT(q.path), SHORT(f.path), SHORT(marks.path)
    paths = PATHS[ex].split()
    order = [p.split("_")[0] for p in m["path_order"].split(">")]
    need(m["status"] == "ok" and m["errors"] in ("[]", [], 0), "run status")
    need(sorted(order) == paths and set(q.P) == set(paths), "path set")
    need(len(q) == PER_PATH[ex] * len(paths) == m["expected_rows"], f"row count {len(q)}")
    need(q.ok.all() and (q.error.fillna("") == "").all(), "failed requests")
    need(not q.duplicated(["P", "seq"]).any(), "duplicate requests")
    need((q.groupby("stream").proc_id.nunique() == 1).all(), "several writers on one stream")
    need((q.t_total_ns > 0).all() and (q.t_state_ns + q.t_infer_ns <= q.t_total_ns).all(), "invalid latency")
    keys, ref = ["proc_id", "seq", "stream", "input_row", "prediction", "stage2_fired"], None
    for p in paths:
        x = q.loc[q.P == p, keys].sort_values(["proc_id", "seq"]).reset_index(drop=True)
        # seq numbers the whole replay; with several clients each process owns the positions of its streams
        need(sorted(x.seq) == list(range(PER_PATH[ex])), f"sequence gap {p}")
        need((x.groupby("stream").input_row.diff().dropna() == 1).all(), f"rows of a stream not consecutive {p}")
        if ref is None:
            ref = x
        need(x.equals(ref), f"input, prediction or gate differs in {p}")
    fr = f[f.P != "B2"]
    need(len(fr) == (len(paths) - ("B2" in paths)) * m["K"], f"final list count {len(fr)}")
    need((fr.list_len == m["W"]).all() and (fr.list_sha256 == fr.ref_sha256).all() and fr.ref_match.all(), "final list mismatch")
    need((fr.groupby("stream").list_sha256.nunique() == 1).all(), "final lists differ between paths")
    env = [json.loads(e.read_text()) for e in folder.glob("env__*.json")]
    need(len(env) == m["C"], "env files")

    red = red.sort_values("wall_ns")
    rows, util1 = [], 0.0
    for p, g in q.groupby("P"):
        t = g.t_total_ns.to_numpy() / 1e6
        s, i = g.t_state_ns.to_numpy() / 1e6, g.t_infer_ns.to_numpy() / 1e6
        k = marks[marks.P == p]
        a, b = k.start_wall_ns.max(), k.end_wall_ns.min()
        a0, b0 = k.start_wall_ns.min(), k.end_wall_ns.max()
        one_proc = g.sort_values(["proc_id", "seq"])
        pos, n = one_proc.groupby("proc_id").cumcount(), one_proc.groupby("proc_id").seq.transform("size")
        late = one_proc[pos >= 1000].t_total_ns.to_numpy() / 1e6
        q1, q4 = one_proc.t_total_ns[pos < n / 4].median(), one_proc.t_total_ns[pos >= 3 * n / 4].median()
        util, util_max, ns = np.nan, np.nan, 0
        r = red[red.proc_id == red.proc_id.min()]
        r = r[(r.wall_ns >= a) & (r.wall_ns <= b)]
        if len(r) > 1:
            cpu, w = (r.used_cpu_sys_main_thread + r.used_cpu_user_main_thread).to_numpy(), r.wall_ns.to_numpy() / 1e9
            util, util_max, ns = (cpu[-1] - cpu[0]) / (w[-1] - w[0]), (np.diff(cpu) / np.diff(w)).max(), len(r)
        # A CPU sample covers the preceding second, so samples from the first second also cover time before the start
        v = vm[(vm.wall_ns >= a + 1e9) & (vm.wall_ns <= b)]
        slow = t > 200
        rows.append(dict(run_id=m["run_id"], experiment=ex, placement=m["placement"], W=m["W"], K=m["K"], C=m["C"], repeat=m["repeat"],
            nvm=q.vm.nunique(), layout=m["vm_layout"], P=p, n=len(g), p50=np.quantile(t, .5), p99=np.quantile(t, .99), mean=t.mean(),
            s50=np.quantile(s, .5), smean=s.mean(), i50=np.quantile(i, .5), imean=i.mean(), share=(s / t).mean(), share_ratio=s.mean() / t.mean(),
            n200=slow.sum(), n20_200=((t > 20) & (t <= 200)).sum(), max=t.max(), slow_state_min=(s[slow] / t[slow]).min() if slow.any() else np.nan,
            p50_late=np.quantile(late, .5), q1=q1 / 1e6, q4=q4 / 1e6, gate=g.stage2_fired.mean(),
            window_s=(b - a) / 1e9, rps=((g.wall_end_ns >= a) & (g.wall_end_ns <= b)).sum() / ((b - a) / 1e9), rps_full=len(g) / ((b0 - a0) / 1e9),
            redis=util, redis_max=util_max, redis_n=ns, vmcpu=v.cpu_pct.mean() if len(v) else np.nan))
    info = dict(run_id=m["run_id"], campaign=m["campaign"], experiment=ex, placement=m["placement"], W=m["W"], K=m["K"], C=m["C"], repeat=m["repeat"], layout=m["vm_layout"],
        rows=len(q), finals=len(fr), warm=m["warm"], start_utc=m["start_utc"], wall_s=m["wall_s"], problems="; ".join(bad), logs=len(env),
        kernel="|".join(sorted({e["platform"] for e in env})), python="|".join(sorted({e["python"] for e in env})), redis="|".join(sorted({e["redis_server"] for e in env})),
        packages="|".join(sorted({json.dumps(e["packages"], sort_keys=True) for e in env})), input_sha="|".join(sorted({e["input_array_sha256"] for e in env})),
        model_sha="|".join(sorted({json.dumps(e["artefact_sha256"], sort_keys=True) for e in env})), code_sha="|".join(sorted({json.dumps(e["code_sha256"], sort_keys=True) for e in env})),
        purge="|".join(sorted({str(e["purge_rows"]) for e in env})), vms="|".join(sorted(set(q.vm))))
    return info, rows, set(q.input_row.unique().tolist())


if __name__ == "__main__":
    dirs, out = [Path(d) for d in sys.argv[1:4]], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    folders = [r.parent for d in dirs for r in sorted(d.glob("*/run.json"))]
    stray = [str(x.name) for d in dirs for x in d.iterdir() if not (x / "run.json").exists()]
    with Pool(2) as pool:
        res = pool.map(one, folders, chunksize=4)
    info = pd.DataFrame([r[0] for r in res])
    info.to_csv(out / "runs.csv", index=False)
    pd.DataFrame([x for r in res for x in r[1]]).to_csv(out / "metrics.csv", index=False)
    rows = {}
    for i, _, s in res:
        rows.setdefault(i["experiment"], set()).update(s)
    union = set().union(*rows.values())
    json.dump(dict({k: len(v) for k, v in rows.items()}, union=len(union), first=min(union), last=max(union), entries_without_run_json=stray), open(out / "input_rows.json", "w"), indent=1)
    print(info.groupby(["experiment", "campaign"]).agg(runs=("run_id", "nunique"), rows=("rows", "sum"), finals=("finals", "sum"), logs=("logs", "sum")))
    print("runs with problems:", int((info.problems != "").sum()), info[info.problems != ""][["run_id", "problems"]].head().to_string())
    print("duplicate conditions:", int(info.duplicated(["experiment", "placement", "W", "K", "C", "repeat", "layout"]).sum()))
    print(json.dumps({k: len(v) for k, v in rows.items()}), "union", len(union), "entries without run.json", stray)
    for c in ["kernel", "python", "redis", "packages", "input_sha", "model_sha", "code_sha", "purge", "warm"]:
        print(c, info.groupby("experiment")[c].nunique().to_dict(), "distinct overall", info[c].nunique())
