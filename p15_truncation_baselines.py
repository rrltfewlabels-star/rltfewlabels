"""Simple list-truncation baselines on the same queries and folds as the Choppy comparison (exploratory).

For each seed and collection the script rebuilds the per-query F1 curves used by
``p4_choppy_confirm`` and evaluates cut-off rules that need no neural model: a fixed depth, the
best fixed depth chosen on the training folds (greedy-k, same folds as Choppy), and the position of
the largest gap between consecutive scores (the heuristic of adaptive-k retrieval, searched in the
first 90 % of the list).  Their F1 is compared with the F1 that Choppy obtained with the
deterministic score (D), the score-shape features (DSHAPE) and the MC-Dropout statistics (B), read
from the per-query files written by ``p4_choppy_confirm``.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.argv = [sys.argv[0]]
import p4_choppy_confirm as P4  # noqa: E402

E, T = Path.home() / "replica_cohen" / "extras", Path.home() / "replica_cohen" / "bc-rag-app" / "results" / "ecir"
QRELS = {"dl19": T / "trecdl19" / "trecdl19_qrels.csv", "dl20": T / "trecdl20" / "bm25_pool" / "dl20_qrels.csv"}
FIXED, REPS = (5, 10, 20, 50), 10


def baselines(C, gap):
    """Per-query F1 of each rule; ``C`` is (queries, depth) F1 at every cut, ``gap`` the score gaps."""
    nq, n = C.shape; out = {f"fixed{k}": C[:, k - 1] for k in FIXED}
    g = np.zeros((REPS, nq))
    for rep in range(REPS):
        fold = np.random.RandomState(rep).permutation(nq) % 5
        for k in range(5):
            g[rep, fold == k] = C[fold == k, C[fold != k].mean(0).argmax()]
    out["greedy"] = g.mean(0)
    out["maxgap"] = C[np.arange(nq), gap[:, : int(0.9 * n)].argmax(1)]
    out["oracle"] = C.max(1)
    return out


rows = []
for seed in (1, 2, 3, 4, 5):
    suf = "" if seed == 1 else f"-s{seed}"
    for name in ("dl19", "dl20"):
        stem = E / f"bert-l2{suf}_dl{name[2:]}_B_head-only_Cohen_detD"
        cand = pd.read_csv(f"{stem}_candidates.csv", dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
        qids, X, C = P4.build(cand, np.load(f"{stem}_samples.npy").astype(np.float64), QRELS[name])
        b = baselines(C["det"], X["DSHAPE"][:, :, 1])
        pq = pd.read_csv(P4.OUT / f"p4_choppy_full{'' if seed == 1 else f'_s{seed}'}_{name}_perquery.csv", dtype={"query_id": str}).set_index("query_id").loc[qids]
        assert np.allclose(pq["oracle_det"], b["oracle"])
        rows.append(pd.DataFrame({"collection": name, "seed": seed, "query_id": qids, **b,
                                  **{f"choppy_{v}": pq[f"F1_{v}"].to_numpy() for v in ("D", "DSHAPE", "B")}, "oracle_mu": pq["oracle_mu"].to_numpy()}))
A = pd.concat(rows, ignore_index=True)
A.to_csv(P4.OUT / "p15_truncation_baselines_perquery.csv", index=False)
M = A.groupby(["collection", "query_id"]).mean(numeric_only=True).drop(columns="seed").reset_index()
cols = [f"fixed{k}" for k in FIXED] + ["greedy", "maxgap", "choppy_D", "choppy_DSHAPE", "choppy_B"]
for label, sub in [("dl19", M[M.collection == "dl19"]), ("dl20", M[M.collection == "dl20"]), ("pooled", M)]:
    print(f"\n== {label}: {len(sub)} queries, mean over 5 seeds; F1 and percent of oracle ==")
    for c in cols:
        orc = sub["oracle_mu" if c == "choppy_B" else "oracle"].mean()
        print(f"  {c:14s} F1 {sub[c].mean():.4f}  {100 * sub[c].mean() / orc:6.2f} %")
    for a, b in [("choppy_DSHAPE", "greedy"), ("choppy_D", "greedy"), ("choppy_DSHAPE", "fixed10"), ("choppy_DSHAPE", "maxgap"), ("greedy", "maxgap")]:
        d = sub[a] - sub[b]
        print(f"  {a} - {b}: {d.mean():+.4f} F1, p={ttest_rel(sub[a], sub[b]).pvalue:.3f}, better in {(d > 0).sum()}/{len(d)}")
