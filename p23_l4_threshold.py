"""Cut-off rules on the BERT-L4 re-rankers (TREC DL 2019 and 2020, three seeds; exploratory replication of p17).

Same folds, grid and rules as ``p17_threshold_rules``; the Choppy results come from the per-query
files that ``p4_choppy_confirm --key l4`` wrote on the same machine as the models.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.argv = [sys.argv[0]]
import p19_robustness_transfer as P  # noqa: E402  (provides load, cut and the quantile-grid fit; grade >= 2, R = all judged)

REPS, OUT = 10, Path(__file__).resolve().parent / "out"
rows = []
for seed in (1, 2, 3):
    suf = "" if seed == 1 else f"-s{seed}"
    for name, qrels in (("dl19", P.SETS["dl19"][1]), ("dl20", P.SETS["dl20"][1])):
        pq = pd.read_csv(OUT / f"p4_choppy_full_l4_s{seed}_{name}_perquery.csv", dtype={"query_id": str})
        cand = pd.read_csv(P.EX / f"bert-l4{suf}_dl{name[2:]}_B_head-only_Cohen_detD_candidates.csv", dtype={"query_id": str, "doc_name": str})
        keep = cand[cand["query_id"].isin(set(pq["query_id"]))]; tmp = OUT / "_p23_tmp.csv"; keep.to_csv(tmp, index=False)
        S, C = P.load(tmp, qrels); tmp.unlink(); nq = len(S)
        order = keep.groupby("query_id", sort=False).size().index.tolist(); pq = pq.set_index("query_id").loc[order]
        assert nq == len(pq) and np.allclose(C.max(1), pq["oracle_det"])
        V = {"thr_raw": S, "thr_drop": -(S[:, :1] - S)}; f1 = {v: np.zeros((REPS, nq)) for v in list(V) + ["greedy"]}
        for rep in range(REPS):
            fold = np.random.RandomState(rep).permutation(nq) % 5
            for k in range(5):
                tr, te = fold != k, fold == k; f1["greedy"][rep, te] = C[te, C[tr].mean(0).argmax()]
                for v, M in V.items():
                    f1[v][rep, te] = C[te][np.arange(te.sum()), P.cut(M[te], P.fit(M[tr], C[tr]))]
        rows.append(pd.DataFrame({"collection": name, "seed": seed, "query_id": order, "oracle": C.max(1), "oracle_mu": pq["oracle_mu"].to_numpy(),
                                  **{v: a.mean(0) for v, a in f1.items()}, **{f"choppy_{v}": pq[f"F1_{v}"].to_numpy() for v in ("D", "DSHAPE", "B")}}))
A = pd.concat(rows, ignore_index=True); A.to_csv(OUT / "p23_l4_threshold_perquery.csv", index=False)
M = A.groupby(["collection", "query_id"]).mean(numeric_only=True).reset_index(); cols = ["greedy", "thr_raw", "thr_drop", "choppy_D", "choppy_B", "choppy_DSHAPE"]
for label, sub in [("dl19", M[M.collection == "dl19"]), ("dl20", M[M.collection == "dl20"]), ("pooled", M)]:
    print(f"\n== BERT-L4, {label}: {len(sub)} queries, mean of 3 seeds; percent of oracle ==")
    print("  " + " | ".join(f"{c} {100 * sub[c].mean() / sub['oracle_mu' if c == 'choppy_B' else 'oracle'].mean():.1f}" for c in cols))
    for a, b in [("thr_drop", "greedy"), ("thr_drop", "choppy_DSHAPE"), ("thr_drop", "choppy_B"), ("thr_drop", "thr_raw"), ("choppy_B", "choppy_D"), ("choppy_D", "greedy")]:
        d = sub[a] - sub[b]; print(f"  {a} - {b}: {d.mean():+.4f} F1, p={ttest_rel(sub[a], sub[b]).pvalue:.4f}, better in {(d > 0).sum()}/{len(d)}")
print("\nper seed, pooled, percent of oracle:")
for seed, sub in A.groupby("seed"):
    print(f"  seed {seed}: " + " | ".join(f"{c} {100 * sub[c].mean() / sub['oracle'].mean():.1f}" for c in ("greedy", "thr_raw", "thr_drop", "choppy_D", "choppy_DSHAPE")))
