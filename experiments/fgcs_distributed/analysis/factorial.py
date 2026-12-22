"""Strict E3-only audit and repeat-paired factorial summaries. No cloud writes."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = {"B1": "B1_RedisFetch", "B3": "B3_LatestFetch",
          "B4": "B4_FusedLua", "B5": "B5_FusedWindow"}
PLACEMENTS = ("L0", "L1", "L2")
WINDOWS = (10, 30, 60, 120)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_records(req, finals, meas, w, k, paths):
    """Non-vacuous checks before a run can be considered complete."""
    require(len(paths) == 4 and set(paths) == set(ENGINE), "wrong E3 path set")
    require(len(req) == 4 * meas, "request count")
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
        require(r.t_total_ns.gt(0).all() and r.t_state_ns.ge(0).all()
                and r.t_infer_ns.ge(0).all()
                and (r.t_state_ns + r.t_infer_ns).le(r.t_total_ns).all(), "invalid latency")
        current = r[keys].reset_index(drop=True)
        if reference is None:
            reference = current
        else:
            require(current.equals(reference), "input, prediction or gate mismatch")
    require(len(finals) == 4 * k, "final list count")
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


def contrasts(b1, b3, b4, b5):
    """Positive values are savings, in ms. Interaction is a difference of savings."""
    return dict(narrow_separate=b1-b3, narrow_fused=b5-b4,
                fuse_full=b1-b5, fuse_latest=b3-b4,
                interaction=(b1-b3)-(b5-b4),
                priority=(b1-b3)-(b1-b5), combined=b1-b4)


def summarize(df, groups, columns, seed=20261222):
    rows = []
    # Same resampling indices for each group of identical repeat count.
    for key, g in df.groupby(groups, sort=True):
        g = g.sort_values("repeat")
        rng = np.random.default_rng(seed)
        ix = rng.integers(0, len(g), size=(10000, len(g)))
        for metric in columns:
            v = g[metric].to_numpy(float)
            lo, hi = np.quantile(v[ix].mean(axis=1), [.025, .975])
            rows.append(dict(zip(groups, key if isinstance(key, tuple) else (key,))) |
                        dict(metric=metric, n_repeats=len(v), mean_ms=v.mean(),
                             ci_low_ms=lo, ci_high_ms=hi, positive=int((v > 0).sum())))
    return pd.DataFrame(rows)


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
    seen, rows, metrics = set(), [], []
    replay_ref = None
    provenance = None
    for file in sorted(a.results.glob("*/run.json")):
        m = json.loads(file.read_text())
        if m.get("campaign") != a.campaign:
            continue
        require(m["experiment"] == "E3" and m["dataset"] == "november2025"
                and m["test_start_utc"] == "historical-replay", f"{file}: wrong campaign protocol")
        key = (m["repeat"], m["placement"], m["W"])
        require(key in expected and key not in seen, f"{file}: unexpected/duplicate condition")
        seen.add(key)
        require(m["status"] == "ok" and m["K"] == 100 and m["C"] == 1
                and m["vm_layout"] == "w1x1" and m["warm"] == a.warm
                and m["meas_per_path"] == a.meas and m["expected_rows"] == 4*a.meas,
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
        require(env["run_id"] == m["run_id"] and env["errors"] == 0
                and env["measured_requests"] == 4*a.meas and env["owned_streams"] == 100
                and env["test_start_utc"] == "historical-replay" and env["purge_rows"] == 0,
                f"{file}: environment mismatch")
        sig = tuple(json.dumps(env[name], sort_keys=True) for name in
                    ("input_array_sha256", "artefact_sha256", "code_sha256", "packages", "cpu_model", "python", "redis_server"))
        if provenance is None:
            provenance = sig
        else:
            require(sig == provenance, f"{file}: environment/model/input changed")
        labels = dict(repeat=key[0], placement=key[1], W=key[2], run_id=m["run_id"])
        for prefix, col, quantile in (("P50", "t_total_ns", .5), ("P99", "t_total_ns", .99),
                                      ("mean", "t_total_ns", None), ("state_mean", "t_state_ns", None)):
            values = {}
            for name, full in ENGINE.items():
                x = q[q.path == full]
                metric = x[col].mean() if quantile is None else x[col].quantile(quantile)
                values[name] = metric / 1e6
                metrics.append(labels | dict(stat=prefix, path=name, latency_ms=values[name]))
            rows.append(labels | dict(stat=prefix) |
                        contrasts(values["B1"], values["B3"], values["B4"], values["B5"]))
    require(seen == expected, f"missing {sorted(expected-seen)}; no partial results reported")
    df = pd.DataFrame(rows)
    columns = list(contrasts(0, 0, 0, 0))
    # Placement moderation: paired difference from L0, for every contrast.
    local = df[df.placement == "L0"].set_index(["repeat", "W", "stat"])
    remote = df[df.placement != "L0"].copy()
    for c in columns:
        remote[c] = remote[c].to_numpy() - local.loc[
            pd.MultiIndex.from_frame(remote[["repeat", "W", "stat"]]), c].to_numpy()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(a.out / "path_repeat_metrics.csv", index=False)
    df.to_csv(a.out / "paired_contrasts.csv", index=False)
    summarize(df, ["placement", "W", "stat"], columns).to_csv(a.out / "factorial_summary.csv", index=False)
    remote.to_csv(a.out / "placement_interactions_by_repeat.csv", index=False)
    summarize(remote, ["placement", "W", "stat"], columns).to_csv(a.out / "placement_interactions.csv", index=False)
    print(f"Validated {len(seen)} runs, {len(seen)*4*a.meas} requests, {len(seen)*400} final lists")


if __name__ == "__main__":
    main()
