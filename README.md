# DASH: per-request records of experiments E1-E4

Measurement records for "Placement-dependent state-access costs in bounded-state streaming inference: A multi-node evaluation of DASH". Recorded on Google Cloud (europe-west2) on 21-23 December 2026.

| Archive | Runs | Measured requests | Code commit |
|---|---:|---:|---|
| `E1_*.zip` | 240 | 6,000,000 | `56de21a` (branch `fgcs-distributed-v2`) |
| `E2a_*.zip` | 40 | 4,000,000 | `56de21a` |
| `E2b_*.zip` | 20 | 2,000,000 | `56de21a` |
| `E3_r00-r09.zip` | 120 | 2,400,000 | `bf9aa9b` (branch `fgcs-factorial-e3`) |
| `E4_r00-r09.zip` | 60 | 1,800,000 | `c0453f3` (branch `fgcs-pipelining-e4`) |
| `E3_excluded_interrupted_repeat.zip` | 5 | 100,000 | `bf9aa9b`; completed runs of the interrupted fifth repeat, not used in the paper |

`rNN` is the repeat, counted from 0. Each archive holds one folder per run:

- `run.json`: condition, order of the paths, status and start time
- `env__*.json`: software versions and SHA-256 digests of input, model files and code, one per client process
- `requests__*.parquet`: one row per request with total, state and inference time in ns, row of the input series, prediction and Stage 2 decision
- `finals__*.parquet`: digest of every final list and of its independent reference
- `marks__*.parquet`: start and end of each path
- `redis_metrics__*.parquet`, `vm_metrics__*.parquet`: one-second resource samples

`ping/` holds the 10,000 `PING` round-trip times per placement. The records contain no market data. The input series is described in the paper.

## Recompute the results

`audit/audit_raw.py` checks every run and writes one row per run and path (`metrics.csv`, included). `audit/audit_claims.py` compares these values with the numbers printed in the paper. Needs Python 3, pandas and pyarrow.

```
mkdir e12 e3 e4
for f in E1_*.zip E2*.zip; do unzip -q "$f" -d e12; done
unzip -q E3_r00-r09.zip -d e3
unzip -q E4_r00-r09.zip -d e4
python audit/audit_raw.py e12 e3 e4 output
```

`sha256sum -c SHA256SUMS` checks the downloaded files.
