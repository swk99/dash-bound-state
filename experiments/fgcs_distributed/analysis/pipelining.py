"""Strict E4-only audit and repeat-paired summaries: pipelining against Lua fusion. No cloud writes."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.factorial import require, summarize  # noqa: E402

ENGINE = {"B1": "B1_RedisFetch", "B3": "B3_LatestFetch", "B4": "B4_FusedLua", "B5": "B5_FusedWindow",
          "B6": "B6_PipelinedLatest", "B7": "B7_PipelinedWindow"}
PLACEMENTS = ("L0", "L1", "L2")
WINDOWS = (30, 120)
N = len(ENGINE)
SEED = 20261223


def validate_records(req, finals, meas, w, k, paths):
    """Same checks as E3, for six paths. Raises on the first violation."""
    require(len(paths) == N and set(paths) == set(ENGINE), "wrong E4 path set")
    require(len(req) == N * meas, "request count")
    require(req["ok"].notna().all() and req["ok"].eq(True).all(), "request errors")
    require(req["proc_id"].eq(0).all(), "unexpected process")
    require(set(req["path"]) == set(ENGINE.values()), "wrong request paths")
    require(not req.duplicated(["path", "seq"]).any(), "duplicate request")
    keys = ["seq", "stream", "input_row", "prediction", "stage2_fired"]
    reference = None
    for path in paths:
        r = req.loc[req.path == ENGINE[path]].sort_values("seq")
        require(r.seq.tolist() == list(range(meas)), "missing sequence")
        require(r[keys].notna().all().all(), "null input or decision")
        require(r.stream.between(0, k - 1).all(), "invalid stream")
        require(r.path_order.eq(paths.index(path)).all(), "wrong path order")
        require(r[["t_total_ns", "t_state_ns", "t_infer_ns"]].notna().all().all(), "missing latency")
        require(r.t_total_ns.gt(0).all() and r.t_state_ns.ge(0).all() and r.t_infer_ns.ge(0).all()
                and (r.t_state_ns + r.t_infer_ns).le(r.t_total_ns).all(), "invalid latency")
        current = r[keys].reset_index(drop=True)
        if reference is None:
            reference = current
        else:
            require(current.equals(reference), "input, prediction or gate mismatch")
    require(len(finals) == N * k, "final list count")
    require(set(finals.path) == set(paths), "wrong final paths")
    require(not finals.duplicated(["path", "stream"]).any(), "duplicate final list")
    for path in paths:
        f = finals.loc[finals.path == path]
        require(set(f.stream) == set(range(k)), "missing final streams")
        require(f.list_len.eq(w).all(), "wrong final window length")
        require(f.ref_match.notna().all() and f.ref_match.eq(True).all(), "reference mismatch")
        require(f.list_sha256.notna().all() and f.list_sha256.eq(f.ref_sha256).all(), "final hash mismatch")
    require(finals.groupby("stream").list_sha256.nunique().eq(1).all(), "final paths differ")
    return reference


def contrasts(v):
    """v maps path to latency in ms. See E4_PIPELINING.md for the meaning of each sign."""
    return dict(
        pipe_minus_lua_latest=v["B6"] - v["B4"],  # primary; positive: Lua fusion is faster
        pipe_minus_lua_full=v["B7"] - v["B5"],    # primary; positive: Lua fusion is faster
        pipe_saves_latest=v["B3"] - v["B6"], pipe_saves_full=v["B1"] - v["B7"],
        lua_saves_latest=v["B3"] - v["B4"], lua_saves_full=v["B1"] - v["B5"],
        narrow_separate=v["B1"] - v["B3"], narrow_pipe=v["B7"] - v["B6"], narrow_lua=v["B5"] - v["B4"],
        priority_pipe=v["B7"] - v["B3"],          # positive: narrowing alone saves more than pipelining alone
        priority_lua=v["B5"] - v["B3"],           # positive: narrowing alone saves more than Lua fusion alone
        interaction_pipe=(v["B1"] - v["B3"]) - (v["B7"] - v["B6"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--campaign", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--meas", type=int, default=5000)
    p.add_argument("--warm", type=int, default=200)
    a = p.parse_args()
    require(a.repeats > 0 and a.meas >= 100 and a.warm >= 0, "invalid protocol")
    expected = set(itertools.product(range(a.repeats), PLACEMENTS, WINDOWS))
    seen, rows, metrics, replay_ref, provenance = set(), [], [], None, None
    for file in sorted(a.results.glob("*/run.json")):
        m = json.loads(file.read_text())
        if m.get("campaign") != a.campaign:
            continue
        require(m["experiment"] == "E4" and m["dataset"] == "november2025"
                and m["test_start_utc"] == "historical-replay", f"{file}: wrong campaign protocol")
        key = (m["repeat"], m["placement"], m["W"])
        require(key in expected and key not in seen, f"{file}: unexpected/duplicate condition")
        seen.add(key)
        require(m["status"] == "ok" and m["K"] == 100 and m["C"] == 1 and m["vm_layout"] == "w1x1"
                and m["warm"] == a.warm and m["meas_per_path"] == a.meas and m["expected_rows"] == N * a.meas,
                f"{file}: incomplete or protocol mismatch")

        def single(pattern):
            files = list(file.parent.glob(pattern))
            require(len(files) == 1, f"{file}: expected exactly one {pattern}")
            return files[0]

        q = pd.read_parquet(single("requests__*.parquet"))
        f = pd.read_parquet(single("finals__*.parquet"))
        for frame in (q, f):
            for name in ("run_id", "dataset", "experiment", "placement", "repeat", "W", "K", "C", "vm_layout"):
                require(frame[name].eq(m[name]).all(), f"{file}: {name} mismatch")
        ref = validate_records(q, f, a.meas, m["W"], 100, m["path_order"].split(">"))
        if replay_ref is None:
            replay_ref = ref
        else:
            require(ref.equals(replay_ref), f"{file}: replay or prediction changed across conditions")
        env = json.loads(single("env__*.json").read_text())
        require(env["run_id"] == m["run_id"] and env["errors"] == 0 and env["measured_requests"] == N * a.meas
                and env["owned_streams"] == 100 and env["test_start_utc"] == "historical-replay"
                and env["purge_rows"] == 0, f"{file}: environment mismatch")
        sig = tuple(json.dumps(env[n], sort_keys=True) for n in
                    ("input_array_sha256", "artefact_sha256", "code_sha256", "packages", "cpu_model", "python", "redis_server"))
        if provenance is None:
            provenance = sig
        else:
            require(sig == provenance, f"{file}: environment/model/input changed")
        labels = dict(repeat=key[0], placement=key[1], W=key[2], run_id=m["run_id"])
        for stat, col, quantile in (("P50", "t_total_ns", .5), ("P99", "t_total_ns", .99),
                                    ("mean", "t_total_ns", None), ("state_mean", "t_state_ns", None)):
            v = {}
            for name, full in ENGINE.items():
                x = q.loc[q.path == full, col]
                v[name] = (x.mean() if quantile is None else x.quantile(quantile)) / 1e6
                metrics.append(labels | dict(stat=stat, path=name, latency_ms=v[name]))
            rows.append(labels | dict(stat=stat) | contrasts(v))
    require(seen == expected, f"missing {sorted(expected - seen)}; no partial results reported")
    df = pd.DataFrame(rows)
    cols = list(contrasts(dict.fromkeys(ENGINE, 0)))
    pooled = df.groupby(["placement", "stat", "repeat"], as_index=False)[cols].mean()  # cells within a repeat first
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(a.out / "path_repeat_metrics.csv", index=False)
    df.to_csv(a.out / "paired_contrasts.csv", index=False)
    summarize(df, ["placement", "W", "stat"], cols, SEED).to_csv(a.out / "pipelining_summary.csv", index=False)
    summarize(pooled, ["placement", "stat"], cols, SEED).to_csv(a.out / "pipelining_summary_pooled.csv", index=False)
    print(f"Validated {len(seen)} runs, {len(seen) * N * a.meas} requests, {len(seen) * N * 100} final lists")


if __name__ == "__main__":
    main()
