"""Stage run outputs to GCS and append them to BigQuery, then verify row counts.

Called by coordinator.py after each repeat (no run active). A run whose BigQuery
row count differs from its expected count is reported, never deleted.
"""
import argparse
import glob
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TABLES = ["requests", "finals", "marks", "vm_metrics", "redis_metrics"]


def sh(*cmd):
    r = subprocess.run(list(cmd), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout


def bq_load(dataset, table, src, fmt):
    sh("bq", "load", f"--source_format={fmt}", "--schema_update_option=ALLOW_FIELD_ADDITION",
       *(["--autodetect"] if fmt == "NEWLINE_DELIMITED_JSON" else []), f"{dataset}.{table}", src)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--bucket", required=True)
    a.add_argument("--dataset", required=True, help="PROJECT:dash_dist")
    a.add_argument("--runs", nargs="+", required=True, help="local run directories")
    a = a.parse_args()
    problems = []
    for d in map(Path, a.runs):
        run = json.loads((d / "run.json").read_text())
        rid = run["run_id"]
        prefix = f"{a.bucket.rstrip('/')}/{run['campaign']}/{rid}"
        sh("gcloud", "storage", "cp", "-r", str(d) + "/*", prefix + "/")
        for t in TABLES:
            if glob.glob(str(d / f"{t}__*.parquet")):
                bq_load(a.dataset, t, f"{prefix}/{t}__*.parquet", "PARQUET")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            for e in sorted(d.glob("env__*.json")):
                env = json.loads(e.read_text())
                for k in ("packages", "artefact_sha256", "code_sha256"):  # keys with dots -> JSON strings
                    env[k] = json.dumps(env[k])
                f.write(json.dumps(env) + "\n")
            env_path = f.name
        if Path(env_path).stat().st_size:
            bq_load(a.dataset, "environment", env_path, "NEWLINE_DELIMITED_JSON")
        n = int(json.loads(sh("bq", "query", "--nouse_legacy_sql", "--format=json",
                              f"SELECT COUNT(*) AS n FROM `{a.dataset.replace(':', '.')}.requests` "
                              f"WHERE run_id = '{rid}'"))[0]["n"])
        run["bq_rows"] = n
        run["load_check"] = "ok" if n == run["expected_rows"] and run["status"] == "ok" else "incomplete"
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write(json.dumps(run) + "\n")
        bq_load(a.dataset, "runs", f.name, "NEWLINE_DELIMITED_JSON")
        if run["load_check"] != "ok":
            problems.append(f"{rid}: status={run['status']} rows={n}/{run['expected_rows']}")
        print(f"loaded {rid}: {n} rows ({run['load_check']})", flush=True)
    if problems:
        print("INCOMPLETE RUNS (kept, not deleted):\n" + "\n".join(problems), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
