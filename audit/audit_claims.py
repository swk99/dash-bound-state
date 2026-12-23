"""Step 2 of 2: compare the numbers printed in the paper with values recomputed from metrics.csv (step 1).

Usage: python audit_claims.py OUT_DIR PAPER.tex PAPER_DATA_DIR [RTT_DIR]
Status: MATCH (equal at the printed precision), ROUNDING ONLY (interval end inside the spread of 40 bootstrap
seeds, or one unit in the last printed digit from rounding twice), MISMATCH.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT, TEX, DATA = Path(sys.argv[1]), Path(sys.argv[2]).read_text(), Path(sys.argv[3])
M = pd.read_csv(OUT / "metrics.csv")
RUNS = pd.read_csv(OUT / "runs.csv")
PL, WS = ["L0", "L1", "L2"], [10, 30, 60, 120]
IDX = [np.random.default_rng(s).integers(0, 10, (10_000, 10)) for s in range(40)]
reg = []


def f(x, d):
    return f"{x + 0.0:.{d}f}".replace("-0." + "0" * d, "0." + "0" * d) if d else f"{x:.0f}"


def add(loc, what, printed, value, dec, unit="ms", formula="", spread=None):
    rec, printed = f(value, dec), str(printed)
    if rec == printed:
        st = "MATCH"
    elif spread is not None and float(f(min(spread), dec)) <= float(printed) <= float(f(max(spread), dec)):
        st = "ROUNDING ONLY"
    elif abs(value - float(printed)) <= 0.5 * 10 ** -dec * 1.0001 + 1e-12:
        st = "ROUNDING ONLY"
    else:
        st = "MISMATCH"
    reg.append(dict(location=loc, claim=what, printed=printed, recomputed=f"{value:.6g}", unit=unit, difference=f"{value - float(printed):.2g}",
                    source="metrics.csv from raw Parquet", formula=formula, status=st))


def below(loc, what, bound, value, unit):
    """The paper says 'less than bound'; compared with the unrounded value."""
    reg.append(dict(location=loc, claim=what, printed=f"<{bound}", recomputed=f"{value:.6g}", unit=unit, difference=f"{value - bound:.2g}",
                    source="metrics.csv from raw Parquet", formula="strict upper bound", status="MATCH" if value < bound else "MISMATCH"))


def ci(loc, what, printed, x, dec=3, unit="ms", formula="", npos=None):
    """printed: 'm [lo, hi]'"""
    x = np.asarray(x, float)
    assert len(x) == 10, (loc, what, len(x))
    m, lo, hi = re.findall(r"-?\d+\.?\d*", printed)
    q = np.array([np.percentile(x[i].mean(1), [2.5, 97.5]) for i in IDX])
    formula = formula or "mean of 10 paired repeat differences; 95% percentile bootstrap over repeats"
    add(loc, what, m, x.mean(), dec, unit, formula)
    add(loc, what + ", lower", lo, q[0, 0], dec, unit, formula, q[:, 0])
    add(loc, what + ", upper", hi, q[0, 1], dec, unit, formula, q[:, 1])
    if npos is not None:
        add(loc, what + ", positive repeats", npos, float((x > 0).sum()), 0, "repeats")


def piv(ex, col, idx=("placement", "W", "K", "repeat")):
    return M[M.experiment == ex].pivot_table(index=list(idx), columns="P", values=col)


def table(label):
    env = next(m.group(0) for m in re.finditer(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", TEX, re.S) if "\\label{%s}" % label in m.group(0))
    body = env.replace("$-$", "-").replace("--", "~").replace("\\,", "")
    return [[c.strip() for c in r.split("&")] for r in re.split(r"\\\\", body) if "&" in r]


e1 = {c: piv("E1", c) for c in ["p50", "p99", "mean", "s50", "smean", "i50", "imean", "share", "share_ratio", "p50_late", "q1", "q4"]}
e3 = {c: piv("E3", c, ("placement", "W", "repeat")) for c in ["p50", "p99", "mean", "imean"]}
e4 = {c: piv("E4", c, ("placement", "W", "repeat")) for c in ["p50", "p99", "mean"]}
rep = lambda d: d.groupby(["placement", "repeat"]).mean()

# ---- Tables, every numeric cell ----
T = "Table 3 (tab:pooled)"
pair, rows = None, [r for r in table("tab:pooled") if re.search(r"L[012]", r[1] if len(r) > 1 else "")]
names = [("B1", "B3")] * 3 + [("B3", "B4")] * 3 + [("B4", "A")] * 3
assert len(rows) == 9
for (a, b), r in zip(names, rows):
    for cell, met in zip(r[2:5], ["p50", "s50", "i50"]):
        ci(T, f"{a}-{b} {r[1]} {met}", cell, rep(e1[met][a] - e1[met][b])[r[1]])

T = "Table 4 (tab:e3)"
v = e3["p50"]
E3C = [v.B1 - v.B3, v.B5 - v.B4, v.B1 - v.B5, v.B3 - v.B4, v.B5 - v.B3, (v.B1 - v.B3) - (v.B5 - v.B4)]
rows = [r for r in table("tab:e3") if "[" in " ".join(r[1:]) ]
assert len(rows) == 6
for r, d in zip(rows, E3C):
    for j, pl in enumerate(PL):
        ci(T, f"{r[0][-60:]} {pl}", r[1 + 2 * j], rep(d)[pl], npos=r[2 + 2 * j])

T = "Table 5 (tab:e4)"
v = e4["p50"]
rows = [r for r in table("tab:e4") if re.match(r".*L[012]$", r[0], re.S)]
assert len(rows) == 6
for r in rows:
    pl, w = r[0][-2:], int(r[1])
    for cell, (a, b) in zip(r[2:8], [("B3", "B4"), ("B3", "B6"), ("B6", "B4"), ("B1", "B5"), ("B1", "B7"), ("B7", "B5")]):
        ci(T, f"{a}-{b} {pl} W={w}", cell, (v[a] - v[b]).loc[pl, w])

cell_rows = lambda lab: [r for r in table(lab) if re.match(r".*L[012]$", r[0], re.S)]
P5 = ["A", "B1", "B2", "B3", "B4"]
rows = cell_rows("tab:e1cells"); assert len(rows) == 24
for r in rows:
    pl, k, w = r[0][-2:], int(r[1]), int(r[2])
    for j, p in enumerate(P5):
        add("Table A.6 (tab:e1cells)", f"P50 {pl} K={k} W={w} {p}", r[3 + j], e1["p50"][p].loc[pl, w, k].mean(), 3, formula="mean over 10 repeats of run P50")
        add("Table A.6 (tab:e1cells)", f"P99 {pl} K={k} W={w} {p}", r[9 + j], e1["p99"][p].loc[pl, w, k].median(), 3, formula="median over 10 repeats of run P99")
rows = cell_rows("tab:contrasts"); assert len(rows) == 24
for r in rows:
    pl, k, w = r[0][-2:], int(r[1]), int(r[2])
    for j, (a, b) in enumerate([("B1", "B3"), ("B3", "B4"), ("B4", "A")]):
        ci("Table A.7 (tab:contrasts)", f"{a}-{b} {pl} K={k} W={w}", r[3 + 2 * j], (e1["p50"][a] - e1["p50"][b]).loc[pl, w, k], npos=r[4 + 2 * j])
rows = cell_rows("tab:p99"); assert len(rows) == 24
for r in rows:
    pl, k, w = r[0][-2:], int(r[1]), int(r[2])
    for j, p in enumerate(P5):
        x = e1["p99"][p].loc[pl, w, k]
        for name, pr, val in zip(["mean", "min", "max"], re.findall(r"\d+\.\d+", r[3 + j]), [x.mean(), x.min(), x.max()]):
            add("Table A.8 (tab:p99)", f"P99 {name} {pl} K={k} W={w} {p}", pr, val, 2, formula=name + " over 10 repeats of run P99")
v = e3["p50"]
rows = cell_rows("tab:e3cells"); assert len(rows) == 12
for r in rows:
    pl, w = r[0][-2:], int(r[1])
    for j, (n, d) in enumerate([("narrow alone", v.B1 - v.B3), ("fuse alone", v.B1 - v.B5), ("B5-B3", v.B5 - v.B3), ("interaction", (v.B1 - v.B3) - (v.B5 - v.B4))]):
        ci("Table A.9 (tab:e3cells)", f"{n} {pl} W={w}", r[2 + 2 * j], d.loc[pl, w], npos=r[3 + 2 * j])
rows = [r for r in table("tab:e2") if re.search(r"E2[ab]$", r[0])]; assert len(rows) == 30
g2 = M[M.experiment.isin(["E2a", "E2b"])].groupby(["experiment", "C", "nvm", "P"])[["p50", "p99", "i50", "rps", "redis", "vmcpu"]].mean()
for r in rows:
    key = (r[0][-3:], int(r[1]), int(r[2]), r[3])
    for pr, col, dec, sc, u in zip(r[4:10], ["p50", "p99", "i50", "rps", "redis", "vmcpu"], [3, 3, 3, 0, 1, 0], [1, 1, 1, 1, 100, 1], ["ms"] * 3 + ["1/s", "%", "%"]):
        add("Table A.11 (tab:e2)", f"{col} {key}", pr, sc * g2.loc[key, col], dec, u, "mean over 10 repeats")
if "\\label{tab:e4prio}" in TEX:
    v = e4["p50"]
    rows = cell_rows("tab:e4prio"); assert len(rows) == 6
    for r in rows:
        pl, w = r[0][-2:], int(r[1])
        for j, (n, d) in enumerate([("B5-B3", v.B5 - v.B3), ("B7-B3", v.B7 - v.B3), ("excess script", v.B3 + v.B5 - v.B1 - v.B4), ("excess pipeline", v.B3 + v.B7 - v.B1 - v.B6)]):
            ci("Table A.10 (tab:e4prio)", f"{n} {pl} W={w}", r[2 + 2 * j], d.loc[pl, w], npos=r[3 + 2 * j])

# ---- Text: Method ----
L = "Sections 4 and 5.1"
n_runs, n_req, n_fin = RUNS.groupby("experiment").run_id.nunique(), RUNS.groupby("experiment").rows.sum(), RUNS.groupby("experiment").finals.sum()
for ex, r, q in [("E1", 240, 6e6), ("E2a", 40, 4e6), ("E2b", 20, 2e6), ("E3", 120, 2.4e6), ("E4", 60, 1.8e6)]:
    add(L, f"runs {ex}", r, float(n_runs[ex]), 0, "runs"); add(L, f"requests {ex}", int(q), float(n_req[ex]), 0, "requests")
add(L, "runs, total", 480, float(n_runs.sum()), 0, "runs"); add(L, "requests, total", 16200000, float(n_req.sum()), 0, "requests")
add(L, "final lists, total", 156480, float(n_fin.sum()), 0, "lists")
add(L, "process logs", 590, float(RUNS.logs.sum()), 0, "logs")
add(L, "runs with a failed integrity check", 0, float(RUNS.problems.fillna("").ne("").sum()), 0, "runs")
import json
add(L, "distinct input rows E1-E4", 23314, float(json.loads((OUT / "input_rows.json").read_text())["union"]), 0, "rows", "union of input_row over all requests")
g = lambda ex, k: 100 * M[(M.experiment.isin(ex)) & (M.K == k)].gate.mean()
for n, pr, x in [("E1 K=1", 58.0, g(["E1"], 1)), ("E1 K=100", 64.1, g(["E1"], 100)), ("E3", 64.1, g(["E3"], 100)), ("E4", 64.1, g(["E4"], 100)), ("E2", 61.9, g(["E2a", "E2b"], 100))]:
    add(L, f"Stage 2 rate {n}", pr, x, 1, "%")
add(L, "fewest Redis samples per run and path in E2", 4, float(M[M.experiment.isin(["E2a", "E2b"])].redis_n.min()), 0, "samples")
q = M[M.experiment.isin(["E1", "E2a", "E2b"])].groupby(["experiment", "P"])[["q1", "q4"]].mean()
add(L, "largest mean drift, first to last quarter", 1.1, (100 * (q.q4 / q.q1 - 1)).abs().max(), 1, "%", "ratio of mean quarter medians per path, E1 and E2")
dd = max(abs((rep(e1["p50"][a] - e1["p50"][b]) - rep(e1["p50_late"][a] - e1["p50_late"][b])).groupby("placement").mean()).max() for a, b in [("B1", "B3"), ("B3", "B4"), ("B4", "A")])
reg.append(dict(location=L, claim="warm-up sensitivity of pooled contrasts at most 0.002", printed="<=0.002", recomputed=f"{dd:.4f}", unit="ms", difference="", source="metrics.csv from raw Parquet", formula="contrast without first 1,000 requests minus contrast", status="MATCH" if dd <= 0.00249 else "MISMATCH"))
if len(sys.argv) > 4:
    for pl, a, b in [("L0", 100, 127), ("L1", 153, 270), ("L2", 1094, 1854)]:
        r = pd.read_parquet(Path(sys.argv[4]) / f"{pl}.parquet"); col = [c for c in r.columns if "ns" in c or "rtt" in c][0]
        x = r[col].to_numpy(float); x = x / 1e3 if np.median(x) > 5e4 else x * 1000 if np.median(x) < 10 else x
        add(L, f"PING median {pl} (n={len(x)})", a, np.median(x), 0, "us"); add(L, f"PING P99 {pl}", b, np.quantile(x, .99), 0, "us")

# ---- Text: E1 ----
L = "Section 5.2"
sh = e1["share"].groupby("placement").mean() * 100
for pl, a, b in [("L0", 22, 39), ("L1", 25, 42), ("L2", 56, 69)]:
    s = sh.loc[pl, ["A", "B1", "B3", "B4"]]
    add(L, f"state share, smallest path {pl}", a, s.min(), 0, "%", "mean of request-level fractions"); add(L, f"state share, largest path {pl}", b, s.max(), 0, "%", "mean of request-level fractions")
x = rep(e1["p50"].B3 - e1["p50"].B4)
ci(L, "second exchange L1-L0", "0.035 [0.028, 0.041]", x["L1"] - x["L0"]); ci(L, "second exchange L2-L0", "1.106 [1.086, 1.128]", x["L2"] - x["L0"])
rd = (e1["p50"].B1 - e1["p50"].B3).groupby(["placement", "repeat", "W"]).mean().unstack("W")[WS]
m = rd.groupby("placement").mean()
for n, pr, val in [("W=10 min", 0.03, m[10].min()), ("W=10 max", 0.06, m[10].max()), ("W=120 min", 0.41, m[120].min()), ("W=120 max", 0.49, m[120].max())]:
    add(L, "full-window read " + n, pr, val, 2)
sl = {pl: np.polyfit(WS, rd.loc[pl].T.values, 1)[0] * 1000 for pl in PL}
for pl, pr in [("L0", "3.2 [3.0, 3.4]"), ("L1", "3.3 [3.0, 3.6]"), ("L2", "4.1 [3.9, 4.3]")]:
    ci(L, "slope " + pl, pr, sl[pl], 1, "us/entry")
ci(L, "slope L2-L0", "1.0 [0.6, 1.2]", sl["L2"] - sl["L0"], 1, "us/entry", npos=9)
c = e1["p50"].groupby(["placement", "W", "K"]).mean()
for pl, pr in [("L0", 22.6), ("L1", 24.1), ("L2", 40.0)]:
    add(L, f"B1 to B4 reduction {pl}", pr, 100 * (1 - e1["p50"].B4 / e1["p50"].B1).groupby("placement").mean()[pl], 1, "%", "mean of run-level reductions")
ci(L, "inference part of B3-B4 L2, mean", "0.151 [0.142, 0.161]", rep(e1["imean"].B3 - e1["imean"].B4)["L2"]); ci(L, "B3-B4 L2, mean latency", "1.321 [1.180, 1.432]", rep(e1["mean"].B3 - e1["mean"].B4)["L2"])
ci(L, "inference part of B3-B4 L2 in E3", "0.050 [0.043, 0.058]", rep(e3["imean"].B3 - e3["imean"].B4)["L2"])
add(L, "same in E1 at K=100", 0.143, (e1["imean"].B3 - e1["imean"].B4).loc["L2"].xs(100, level="K").mean(), 3)

# ---- Text: E3 ----
L, v = "Section 5.3", e3["p50"]
d = (v.B5 - v.B3).groupby(["placement", "W"]).mean()
for n, pr, val in [("L2 smallest gain of fusing", 0.70, -d["L2"].max()), ("L2 largest gain of fusing", 1.07, -d["L2"].min()), ("L0 W=10", 0.07, -d["L0", 10]), ("L1 W=10", 0.10, -d["L1", 10])]:
    add(L, n, pr, val, 2)
a, b = e1["p50"].xs(100, level="K"), v
rel = max(abs(rep(b[x] - b[y]).groupby("placement").mean() / rep(a[x] - a[y]).groupby("placement").mean() - 1).max() for x, y in [("B1", "B3"), ("B3", "B4")])
reg.append(dict(location=L, claim="shared E1/E3 contrasts differ by about 10% or less", printed="about 10", recomputed=f"{100 * rel:.1f}", unit="%", difference="", source="metrics.csv from raw Parquet", formula="largest relative difference of placement means, K=100", status="MATCH" if rel < 0.105 else "MISMATCH"))
inter = (v.B1 - v.B3) - (v.B5 - v.B4)
bad = M[(M.experiment == "E3") & (M.placement == "L2") & (M.W == 120) & (M.P == "B1")].sort_values("p50").iloc[-1]
add(L, "slow B1 run, median", 5.3, bad.p50, 1); add(L, "slow B1 run, requests above 200 ms", 75, float(bad.n200), 0, "requests")
x = rep(inter)["L2"].drop(bad["repeat"]).to_numpy(); q = np.percentile(x[np.random.default_rng(0).integers(0, 9, (10_000, 9))].mean(1), [2.5, 97.5])
for n, pr, val in [("mean", -0.027, x.mean()), ("lower", -0.042, q[0]), ("upper", -0.012, q[1])]:
    add(L, "interaction L2 averaged over W, without the slow repeat, " + n, pr, val, 3)
ci(L, "fusing minus narrowing, L1 W=30", "0.04 [0.02, 0.06]", (v.B3 - v.B5).loc["L1", 30], 2)
for pl, pr in [("L0", 0.07), ("L1", 0.04), ("L2", -0.96)]:
    add(L, f"B5-B3 mean latency {pl}", pr, rep(e3["mean"].B5 - e3["mean"].B3)[pl].mean(), 2)
for pl, pr in [("L0", "0.07 [0.06, 0.08]"), ("L1", "0.03 [0.01, 0.04]"), ("L2", "-1.03 [-1.07, -0.99]")]:
    ci(L, f"B5-B3 P99 {pl}", pr, rep(e3["p99"].B5 - e3["p99"].B3)[pl], 2)
v9 = e3["p99"]
ci(L, "P99 narrowing L2", "5.6 [0.2, 16.3]", rep(v9.B1 - v9.B3)["L2"], 1); ci(L, "P99 fusing L2", "6.6 [1.2, 17.3]", rep(v9.B1 - v9.B5)["L2"], 1)

# ---- Text: E4 ----
L, v = "Section 5.4", e4["p50"]
for (pl, w), pr in {("L0", 30): "-0.009 [-0.024, 0.007]", ("L0", 120): "0.285 [0.240, 0.330]", ("L1", 30): "-0.054 [-0.076, -0.032]", ("L1", 120): "0.240 [0.203, 0.277]", ("L2", 30): "-1.109 [-1.223, -0.975]", ("L2", 120): "-0.834 [-0.886, -0.776]"}.items():
    ci(L, f"B7-B3 {pl} W={w}", pr, (v.B7 - v.B3).loc[pl, w])
for n, d1 in [("script", v.B3 + v.B5 - v.B1 - v.B4), ("pipeline", v.B3 + v.B7 - v.B1 - v.B6)]:
    for pl, pr in zip(["L0", "L1"], ["0.10 [0.04, 0.16]", "0.13 [0.08, 0.17]"] if n == "script" else ["0.02 [-0.01, 0.05]", "0.05 [0.01, 0.10]"]):
        ci(L, f"excess saving, {n}, {pl} W=120", pr, d1.loc[pl, 120], 2)
mm = v.groupby(["placement", "W"]).mean()
below("Sections 5.4 and 6.1", "largest absolute script-pipeline gap", 0.064, max((mm.B6 - mm.B4).abs().max(), (mm.B7 - mm.B5).abs().max()), "ms")
for loc, pl, pr in [("Abstract", "L0", 0.28), ("Abstract", "L1", 0.24), ("Abstract", "L2", -0.83)]:
    add(loc, f"B7-B3 {pl} W=120", pr, (mm.B7 - mm.B3)[pl, 120], 2)
inc = [(mm.B3 - mm[p])[pl, 120] for p in ["B4", "B6"] for pl in ["L0", "L1"]]
add("Section 6.1", "removing the exchange after narrowing, smallest", 0.16, min(inc), 2); add("Section 6.1", "removing the exchange after narrowing, largest", 0.22, max(inc), 2)
add(L, "repeats in which the script was faster, full window, L1 W=120", 4, float(((v.B7 - v.B5).loc["L1", 120] > 0).sum()), 0, "of 10")
near, far = mm.loc[["L0", "L1"]], mm.loc[["L2"]]
for n, pr, val in [("near min", 0.14, min((near.B3 - near.B6).min(), (near.B1 - near.B7).min())), ("near max", 0.20, max((near.B3 - near.B6).max(), (near.B1 - near.B7).max())), ("cross-zone min", 1.30, min((far.B3 - far.B6).min(), (far.B1 - far.B7).min())), ("cross-zone max", 1.35, max((far.B3 - far.B6).max(), (far.B1 - far.B7).max()))]:
    add(L, "pipeline saving " + n, pr, val, 2, formula="range of cell means")
add(L, "pipeline saving positive in every repeat", 120, float(((v.B3 - v.B6) > 0).sum() + ((v.B1 - v.B7) > 0).sum()), 0, "of 120 repeat-level values")
p9 = e4["p99"]; z = [rep(p9.B6 - p9.B4).groupby("placement").mean().abs().max(), rep(p9.B7 - p9.B5).groupby("placement").mean().abs().max()]
add(L, "largest script-pipeline P99 gap, averaged over W", 0.12, max(z), 2)
r43 = (mm[["B1", "B3", "B4", "B5"]] / e3["p50"].groupby(["placement", "W"]).mean().loc[mm.index][["B1", "B3", "B4", "B5"]] - 1) * 100
add(L, "E4 above E3, smallest", 7, r43.min().min(), 0, "%"); add(L, "E4 above E3, largest", 18, r43.max().max(), 0, "%")

# ---- Text: RQ2, tail ----
L = "Section 5.5"
add(L, "B4-A largest share of the median request", 1, max(100 * rep(e1["p50"].B4 - e1["p50"].A).groupby("placement").mean() / e1["p50"].A.groupby("placement").mean()), 0, "%")
L, v = "Section 5.6", e1["p99"]
med, avg = lambda d: d.groupby(["placement", "repeat"]).median(), rep
for pl, pr in [("L0", "0.16 [0.15, 0.17]"), ("L1", "0.23 [0.22, 0.24]"), ("L2", "1.44 [1.39, 1.48]")]:
    ci(L, f"P99 B3-B4 {pl}, median over cells", pr, med(v.B3 - v.B4)[pl], 2)
z = med(v.B1 - v.B3).groupby("placement").mean()
add(L, "P99 B1-B3 smallest placement", 0.20, z.min(), 2); add(L, "P99 B1-B3 largest placement", 0.22, z.max(), 2)
c = v.groupby(["placement", "W", "K"]).median().loc["L2"]
add(L, "L2 cells with W<=30 where B1 P99 < B3 P99", 3, float((c.B1 < c.B3).loc[[10, 30]].sum()), 0, "of 4 cells")
ci(L, "P99 B3-B4 L2, mean over cells", "-1.12 [-6.27, 1.49]", avg(v.B3 - v.B4)["L2"], 2); ci(L, "P99 B1-B3 L2, mean over cells", "2.80 [0.19, 7.98]", avg(v.B1 - v.B3)["L2"], 2)
R = M[M.P != "B2"]
t = R[(R.experiment == "E1") & (R.placement == "L2")]
add(L, "E1 L2 delays above 200 ms", 1067, float(t.n200.sum()), 0, "requests"); add(L, "their share", 0.067, 100 * t.n200.sum() / t.n.sum(), 3, "%")
add(L, "runs affected of 80", 77, float((t.groupby("run_id").n200.sum() > 0).sum()), 0, "runs"); add(L, "requests between 20 and 200 ms", 0, float(t.n20_200.sum()), 0, "requests")
for p, pr in [("A", 168), ("B4", 229), ("B3", 325), ("B1", 345)]:
    add(L, f"delays {p}", pr, float(t[t.P == p].n200.sum()), 0, "requests")
for ex, pr in [("E3", 0.051), ("E4", 0.048)]:
    s = R[(R.experiment == ex) & (R.placement == "L2")]; add(L, f"share of delays {ex}", pr, 100 * s.n200.sum() / s.n.sum(), 3, "%")
add(L, "slowest request in L0 or L1", 36, R[R.placement != "L2"]["max"].max(), 0); add(L, "largest delay", 2008, R["max"].max(), 0)
add(L, "delays above 200 ms outside L2", 0, float(M[M.placement != "L2"].n200.sum()), 0, "requests")
reg.append(dict(location=L, claim="at least 98% of each delayed E1 request in state access", printed=">=98", recomputed=f"{100 * t.slow_state_min.min():.2f}", unit="%", difference="", source="metrics.csv from raw Parquet", formula="minimum over delayed requests", status="MATCH" if t.slow_state_min.min() >= .98 else "MISMATCH"))
add("Section 4.5", "run-path P99 above 200 ms in E1 L2, of 320", 2, float((t.p99 > 200).sum()), 0, "of 320")

# ---- Text: E2 ----
L = "Section 5.7"
e2 = M[M.experiment.isin(["E2a", "E2b"])]
w = e2[e2.experiment == "E2a"].pivot_table(index=["C", "repeat"], columns="P", values="rps")
wf = e2[e2.experiment == "E2a"].pivot_table(index=["C", "repeat"], columns="P", values="rps_full")
gain = lambda a, b, z: (100 * (z[a] / z[b] - 1)).groupby("C").mean()
for n, z, lo, hi in [("common window", w, 25, 29), ("first start to last finish", wf, 26, 29)]:
    add(L, f"B4 over B1, smallest C, {n}", lo, gain("B4", "B1", z).min(), 0, "%"); add(L, f"B4 over B1, largest C, {n}", hi, gain("B4", "B1", z).max(), 0, "%")
add(L, "repeats with B3>B1 and B4>B3, of 80", 80, float((w.B3 > w.B1).sum() + (w.B4 > w.B3).sum()), 0, "repeats")
s = (w.loc[6] / w.loc[1])[P5]
add(L, "scaling C=1 to 6, smallest path", 3.8, s.mean().min(), 1, "x"); add(L, "scaling, largest path", 4.4, s.mean().max(), 1, "x"); ci(L, "scaling B2", "3.8 [3.7, 3.8]", s.B2, 1, "x")
add(L, "throughput still rising from 4 to 6 clients, paths", 5, float((w.loc[6].mean() > w.loc[4].mean()).sum()), 0, "paths")
below(L, "Redis main thread, highest run mean", 15.7, 100 * e2.redis.max(), "%"); add(L, "Redis main thread, highest one-second value E1/E2", 16.1, 100 * M[M.experiment.isin(["E1", "E2a", "E2b"])].redis_max.max(), 1, "%")
for n, col, lo, hi in [("common window", "rps", 48, 58), ("first start to last finish", "rps_full", 45, 55)]:
    b = e2[e2.experiment == "E2b"].pivot_table(index=["P", "repeat"], columns="nvm", values=col); z = (100 * (b[2] / b[1] - 1)).groupby("P").mean()
    add(L, f"two VMs over one, smallest path, {n}", lo, z.min(), 0, "%"); add(L, f"two VMs over one, largest path, {n}", hi, z.max(), 0, "%")
b = e2[e2.experiment == "E2b"].groupby(["nvm", "P"]).i50.mean()
for n, pr, val in [("shared min", 1.39, b[1].min()), ("shared max", 1.46, b[1].max()), ("separate min", 0.88, b[2].min()), ("separate max", 0.92, b[2].max())]:
    add(L, "inference P50 " + n, pr, val, 2)
L, c = "Section 6.2", e1["p50"].groupby(["placement", "W", "K"]).mean()
for n, pr, val in [("B1 L2", 3.53, c.B1["L2", 30, 100]), ("B1 L0", 1.43, c.B1["L0", 30, 100]), ("B1 L1", 1.49, c.B1["L1", 30, 100]), ("B4 L2", 2.18, c.B4["L2", 30, 100])]:
    add(L, n + " W=30 K=100", pr, val, 2)

# ---- CSV files behind the figures ----
old = pd.read_csv(DATA / "per_run_metrics.csv").merge(M, on=["run_id", "P"], suffixes=("_csv", ""))
o3 = pd.read_csv(DATA / "e3_per_run.csv").merge(M[M.experiment == "E3"], on=["repeat", "placement", "W", "P"])
o4 = pd.read_csv(DATA / "e4_per_run.csv").merge(M[M.experiment == "E4"], on=["repeat", "placement", "W", "P"], suffixes=("_csv", ""))
o2 = pd.read_csv(DATA / "e2_per_run.csv").merge(M, on=["run_id", "P"], suffixes=("_csv", ""))
o1 = pd.read_csv(DATA / "decomp_per_run.csv").merge(M, on=["run_id", "P"], suffixes=("_csv", ""))
for n, size, a, b in [("per_run_metrics.csv p50 (Figs. 4, 7)", 1500, old.p50_csv, old.p50), ("per_run_metrics.csv p99", 1500, old.p99_csv, old.p99), ("decomp_per_run.csv share (Fig. 3)", 1500, o1.share_csv, o1.share),
                      ("decomp_per_run.csv mean (Fig. 3)", 1500, o1.tot, o1["mean"]), ("e3_per_run.csv P50 (Fig. 5)", 480, o3.P50, o3.p50), ("e4_per_run.csv P50", 360, o4.P50, o4.p50), ("e2_per_run.csv rps (Fig. 7)", 300, o2.rps_csv, o2.rps)]:
    dif = (a - b).abs().max()
    reg.append(dict(location="Figure data", claim=f"{n}: {len(a)} rows", printed="0", recomputed=f"{dif:.2g}", unit="largest absolute difference", difference=f"{dif:.2g}", source="CSV in the source package against metrics.csv", formula="", status="MATCH" if len(a) == size and dif < 1e-6 * max(1, b.max()) else "MISMATCH"))

R = pd.DataFrame(reg)
R.to_csv(OUT / "discrepancy_register.csv", index=False)
print(R.status.value_counts().to_string()); print(R.groupby(["location", "status"]).size().to_string())
with pd.option_context("display.width", 220, "display.max_colwidth", 70):
    print(R[R.status == "MISMATCH"][["location", "claim", "printed", "recomputed", "unit"]].to_string())
