"""Few-label calibration of cut-off rules on unseen collections (implements p22_PREESPECIFICACION.md).

Usage: python p22_few_label_confirmation.py --root <dir with out/ and pools/> [--sets a,b,...] [--seed 1] [--r-all] [--rel 1]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

N, DRAWS, NS, BOOT = 200, 200, (5, 10, 20), 10000
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--sets", default="arguana,scidocs,webis-touche2020,climate-fever,nq,hotpotqa")
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--rel", type=int, default=1); ap.add_argument("--r-all", action="store_true")
ap.add_argument("--tag", default=""); ap.add_argument("--outdir", default="out"); ap.add_argument("--group-prefix", default="", help="collections whose name starts with this prefix count as one collection")
A = ap.parse_args(); ROOT = Path(A.root)


def load(name):
    """Scores in ranked order and the F1 of every cut, for the queries with a relevant passage among the candidates."""
    cand = pd.read_csv(ROOT / A.outdir / f"{name}_s{A.seed}_candidates.csv", dtype={"query_id": str, "doc_name": str})
    qr = pd.read_csv(ROOT / "pools" / name / "qrels.csv", dtype={"query_id": str, "doc_name": str}); Rq = qr[qr["rel"] >= A.rel].groupby("query_id").size()
    S, C, total = [], [], 0
    for q, g in cand.groupby("query_id", sort=False):
        assert len(g) == N; total += 1
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= A.rel).astype(float)
        if y.sum() == 0:
            continue
        hits = np.cumsum(y); R = int(Rq[q]) if A.r_all else y.sum()
        S.append(det[o]); C.append(np.where(hits > 0, 2 * hits / (np.arange(1, N + 1) + R), 0.0))
    return np.stack(S), np.stack(C), total


def counts(V, t):
    """Number of passages kept by the threshold t (at least one); V is non-increasing along each row."""
    return np.maximum((V >= t).sum(1), 1)


def fit(V, C):
    """Exact search: every observed value is a candidate; ties go to the larger threshold."""
    T = np.unique(V)[::-1]
    k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)        # (queries, candidates)
    return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def run(S, C):
    nq = len(S); idx = np.arange(nq); V = {"raw": S, "drop": -(S[:, :1] - S), "range": -(S[:, :1] - S) / (S[:, :1] - S[:, -1:] + 1e-8)}
    g = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)
    out = {"oracle": C.max(1), "maxgap": C[idx, g], "adaptive-k": C[idx, np.minimum(g + 5, N - 1)]}
    for n in NS:
        acc = {r: np.zeros(nq) for r in ("fixed", "raw", "drop", "range")}; cnt = np.zeros(nq)
        for d in range(DRAWS):
            perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:n], perm[n:]; cnt[te] += 1
            acc["fixed"][te] += C[te, C[tr].mean(0).argmax()]
            for r in ("raw", "drop", "range"):
                acc[r][te] += C[te, counts(V[r][te], fit(V[r][tr], C[tr])) - 1]
        for r in acc:
            out[f"{r}({n})"] = acc[r] / np.maximum(cnt, 1)
    return pd.DataFrame(out)


def unit(c):
    return A.group_prefix if A.group_prefix and c.startswith(A.group_prefix) else c


def macro_test(R, a, b):
    """Macro-average over collections of the mean difference, with a stratified bootstrap over queries."""
    rng = np.random.RandomState(0); strata = [(unit(c), g[a].to_numpy() - g[b].to_numpy()) for c, g in R.groupby("collection", sort=False)]
    units = sorted({u for u, _ in strata}); size = {u: sum(1 for v, _ in strata if v == u) for u in units}
    w = [1 / (len(units) * size[u]) for u, _ in strata]          # every unit weighs the same; its strata share that weight
    obs = sum(wi * d.mean() for wi, (_, d) in zip(w, strata)); boot = np.zeros(BOOT)
    for wi, (_, d) in zip(w, strata):
        for i in range(0, BOOT, 500):
            boot[i:i + 500] += wi * d[rng.randint(0, len(d), (500, len(d)))].mean(1)
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    per_unit = {u: np.mean([d.mean() for v, d in strata if v == u]) for u in units}
    return obs, np.percentile(boot, 2.5), np.percentile(boot, 97.5), max(p, 1 / BOOT), sum(v > 0 for v in per_unit.values()), len(units)


rows = []
print(f"seed {A.seed}; relevant = stored grade >= {A.rel}; R = {'all judged relevant' if A.r_all else 'relevant among the 200 candidates'}")
for name in A.sets.split(","):
    S, C, total = load(name); r = run(S, C); r.insert(0, "collection", name); rows.append(r)
    print(f"{name}: {len(r)} of {total} pooled queries kept, mean oracle F1 {r['oracle'].mean():.3f}", flush=True)
R = pd.concat(rows, ignore_index=True); R.to_csv(Path(__file__).resolve().parent / "out" / f"p22_perquery_s{A.seed}{A.tag}.csv", index=False)
print(f"scores: {A.outdir}")
cols = ["adaptive-k", "maxgap"] + [f"{r}({n})" for n in NS for r in ("fixed", "raw", "drop", "range")]
print("\npercent of oracle\n" + f"{'':18s}" + " ".join(f"{c:>10s}" for c in cols))
M = []
for name, g in R.groupby("collection", sort=False):
    v = [100 * g[c].mean() / g["oracle"].mean() for c in cols]; M.append(v); print(f"{name:18s}" + " ".join(f"{x:10.1f}" for x in v))
U = pd.DataFrame(M, index=[unit(c) for c in R["collection"].drop_duplicates()]).groupby(level=0, sort=False).mean()
if len(U) < len(M):
    print("-- with the grouped collections averaged into one --")
    for name, v in U.iterrows():
        print(f"{name:18s}" + " ".join(f"{x:10.1f}" for x in v))
print(f"{'macro-average':18s}" + " ".join(f"{x:10.1f}" for x in U.mean(0)))
print("\nmacro-average difference in F1 [95 % bootstrap interval], p, collections with positive difference")
tests = [("PRIMARY A", "drop(10)", "fixed(10)"), ("PRIMARY B", "drop(10)", "adaptive-k"), ("secondary", "drop(10)", "raw(10)"), ("secondary", "drop(10)", "maxgap"),
         ("secondary", "drop(5)", "fixed(5)"), ("secondary", "drop(5)", "adaptive-k"), ("secondary", "drop(5)", "maxgap"), ("secondary", "drop(20)", "fixed(20)"), ("secondary", "drop(20)", "raw(20)"), ("secondary", "range(10)", "drop(10)"), ("secondary", "range(10)", "fixed(10)")]
res = {}
for lab, a, b in tests:
    res[(a, b)] = macro_test(R, a, b); o, lo, hi, p, pos, k = res[(a, b)]
    print(f"  {lab:10s} {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}, positive in {pos}/{k}")
pA, pB = res[("drop(10)", "fixed(10)")][3], res[("drop(10)", "adaptive-k")][3]
hA, hB = (min(1, 2 * pA), max(min(1, 2 * pA), pB)) if pA <= pB else (max(min(1, 2 * pB), pA), min(1, 2 * pB))
print(f"  Holm-adjusted p of the two primary tests: A {hA:.4f}, B {hB:.4f}")
print("\nper collection, drop(10) minus fixed(10) | minus adaptive-k | minus raw(10): mean dF1, paired t-test p, queries better/worse")
for name, g in R.groupby("collection", sort=False):
    s = f"  {name:18s}"
    for b in ("fixed(10)", "adaptive-k", "raw(10)"):
        d = g["drop(10)"] - g[b]; s += f" | {d.mean():+.4f} p={ttest_rel(g['drop(10)'], g[b]).pvalue:.4f} {(d > 0).sum()}/{(d < 0).sum()}"
    print(s)
