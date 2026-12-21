"""Paired, repeat-level bootstrap CIs from the per-repeat table.

Input: CSV of sql/per_repeat.sql, e.g.
  bq query --nouse_legacy_sql --format=csv --max_rows=100000 < sql/per_repeat.sql > per_repeat.csv
Unit of resampling: the repeat. Processes are never treated as replicates.
Outputs: contrasts.csv (B1-B3, B3-B4, B3-A) and interaction.csv (I_placement, E1).
"""
import argparse

import numpy as np
import pandas as pd

CONTRASTS = [("B1_RedisFetch", "B3_LatestFetch"), ("B3_LatestFetch", "B4_FusedLua"),
             ("B3_LatestFetch", "A_ProposedStateful")]
KEYS = ["experiment", "placement", "W", "K", "C", "vm_layout"]


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("per_repeat_csv")
    a.add_argument("--metrics", nargs="+", default=["p50_ms", "p99_ms"])
    a.add_argument("--include-incomplete", action="store_true")
    a = a.parse_args()
    d = pd.read_csv(a.per_repeat_csv)
    if not a.include_incomplete:
        bad = d[d.load_check != "ok"]
        if len(bad):
            print(f"excluding {bad.run_id.nunique()} runs with load_check != ok (listed in excluded_runs.csv)")
            bad[["run_id", "load_check"]].drop_duplicates().to_csv("excluded_runs.csv", index=False)
        d = d[d.load_check == "ok"]
    wide = d.pivot_table(index=KEYS + ["repeat"], columns="path", values=a.metrics)

    rows = []
    for met in a.metrics:
        for hi, lo in CONTRASTS:
            diff = (wide[(met, hi)] - wide[(met, lo)]).dropna()
            for key, g in diff.groupby(level=KEYS):
                mean, lo_ci, hi_ci = boot_ci(g.values)
                rows.append(dict(zip(KEYS, key), metric=met, contrast=f"{hi}-{lo}", n_repeats=len(g),
                                 mean_diff_ms=mean, ci_low=lo_ci, ci_high=hi_ci))
    pd.DataFrame(rows).to_csv("contrasts.csv", index=False)

    # I_placement = (B3-B4)_remote - (B3-B4)_L0, paired by repeat and W, K (E1 only).
    rows = []
    for met in a.metrics:
        e1 = wide.xs("E1", level="experiment")
        fused = (e1[(met, "B3_LatestFetch")] - e1[(met, "B4_FusedLua")]).rename("d").reset_index()
        base = fused[fused.placement == "L0"].set_index(["W", "K", "repeat"])["d"]
        for pl in ("L1", "L2"):
            rem = fused[fused.placement == pl].set_index(["W", "K", "repeat"])["d"]
            inter = (rem - base).dropna()
            for (W, K), g in inter.groupby(level=["W", "K"]):
                mean, lo_ci, hi_ci = boot_ci(g.values)
                rows.append(dict(metric=met, placement=pl, W=W, K=K, n_repeats=len(g),
                                 I_placement_ms=mean, ci_low=lo_ci, ci_high=hi_ci))
    pd.DataFrame(rows).to_csv("interaction.csv", index=False)
    print("wrote contrasts.csv, interaction.csv")


if __name__ == "__main__":
    main()
