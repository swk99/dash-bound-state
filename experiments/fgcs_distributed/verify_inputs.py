"""Check inputs and frozen code before any measurement. Exit 0 only if everything matches.

Usage: verify_inputs.py REPO_ROOT DATA_DIR {original75|november2025}
- Data files: SHA-256 of every flush_*.parquet against the archived manifest
  (original75: manifests/original_expected_sha256.json, november2025:
  manifests/november_file_hashes.json, both from swk99/dash-jss revision-2026-10).
- Frozen code and model artefacts: SHA-256 against the original75 manifest, which
  recorded them at commit 5335376 (engine.py, models.py, config.py, ...).
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN_FILES = ("engine.py", "models.py", "config.py", "redis_state.py")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    repo, data_dir, dataset = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    orig = json.loads((HERE / "manifests/original_expected_sha256.json").read_text())
    if dataset == "original75":
        expected = orig["data_files"]
    elif dataset == "november2025":
        expected = json.loads((HERE / "manifests/november_file_hashes.json").read_text())
    else:
        raise SystemExit(f"unknown dataset {dataset}")
    bad = [n for n, h in expected.items() if not (data_dir / n).is_file() or sha(data_dir / n) != h]
    extra = sorted(p.name for p in data_dir.glob("flush_*.parquet") if p.name not in expected)
    art = [n for n, h in orig["artifacts"].items() if not (repo / n).is_file() or sha(repo / n) != h]
    code = [n for n in FROZEN_FILES if sha(repo / n) != orig["repo_py"][n]]
    out = {"dataset": dataset, "data_files": len(expected), "data_mismatch": bad[:20], "n_data_mismatch": len(bad),
           "unexpected_files": extra[:20], "artefact_mismatch": art, "frozen_code_mismatch": code}
    print(json.dumps(out, indent=1))
    sys.exit(1 if bad or extra or art or code else 0)


if __name__ == "__main__":
    main()
