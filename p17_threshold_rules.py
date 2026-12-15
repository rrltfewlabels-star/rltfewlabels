"""Cross-validated one-parameter cut-off rules on TREC DL 2019 and 2020 (exploratory).

Each rule has a single threshold fitted on the training folds (same folds as ``p4_choppy_confirm``)
and applied to the held-out queries: a fixed depth (greedy-k), a threshold on the raw score, a
threshold on the drop from the top score of the query, on the drop relative to the score range of
the query, and on the per-query z-score.  The per-query F1 is compared with Choppy (D, DSHAPE, B)
from ``p15_truncation_baselines``.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent / "explicacion"))
import build_recorte as BR  # noqa: E402

REPS = 10
P = pd.read_csv(BR.AP / "out" / "p15_truncation_baselines_perquery.csv", dtype={"query_id": str})


def views(S):
    """Monotone per-passage statistics on which a threshold is placed (larger = keep)."""
    top, lo = S[:, :1], S[:, -1:]
    return {"thr_raw": S, "thr_drop": -(top - S), "thr_reldrop": -(top - S) / (top - lo + 1e-8), "thr_z": (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-8)}


def cut(V, t):
    return np.maximum((V >= t).sum(1), 1) - 1


rows = []
for seed in (1, 2, 3, 4, 5):
    for name in ("dl19", "dl20"):
        sub = P[(P.collection == name) & (P.seed == seed)]; kept = sub["query_id"].tolist()
        if seed == 1:
            Q = BR.load(name, kept)
        else:
            import types
            ex = BR.EX; old = pd.read_csv
            def patched(path, *a, **k):
                return old(str(path).replace("bert-l2_dl", f"bert-l2-s{seed}_dl"), *a, **k)
            pd.read_csv = patched; Q = BR.load(name, kept); pd.read_csv = old
        C = np.stack([Q[q]["C"] for q in kept]); S = np.stack([Q[q]["s"] for q in kept]); nq = len(kept)
        assert np.allclose(C.max(1), sub["oracle"].to_numpy())
        V = views(S); f1 = {v: np.zeros((REPS, nq)) for v in V}; idx = np.arange(nq)
        for rep in range(REPS):
            fold = np.random.RandomState(rep).permutation(nq) % 5
            for k in range(5):
                tr, te = fold != k, fold == k
                for v, M in V.items():
                    grid = np.quantile(M[tr], np.linspace(0.3, 0.999, 300))
                    best = max(grid, key=lambda t: C[tr][np.arange(tr.sum()), cut(M[tr], t)].mean())
                    f1[v][rep, te] = C[te][np.arange(te.sum()), cut(M[te], best)]
        rows.append(sub.assign(**{v: f1[v].mean(0) for v in V}))
A = pd.concat(rows, ignore_index=True); A.to_csv(BR.AP / "out" / "p17_threshold_rules_perquery.csv", index=False)
M = A.groupby(["collection", "query_id"]).mean(numeric_only=True).reset_index()
cols = ["fixed20", "greedy", "maxgap", "thr_raw", "thr_z", "thr_reldrop", "thr_drop", "choppy_D", "choppy_B", "choppy_DSHAPE"]
for label, sub in [("dl19", M[M.collection == "dl19"]), ("dl20", M[M.collection == "dl20"]), ("pooled", M)]:
    print(f"\n== {label}: {len(sub)} queries, mean of 5 seeds; percent of oracle ==")
    print("  " + " | ".join(f"{c} {100 * sub[c].mean() / sub['oracle_mu' if c == 'choppy_B' else 'oracle'].mean():.1f}" for c in cols))
    for a, b in [("thr_drop", "greedy"), ("thr_drop", "choppy_DSHAPE"), ("thr_drop", "thr_raw"), ("thr_raw", "greedy"), ("thr_reldrop", "greedy")]:
        d = sub[a] - sub[b]; print(f"  {a} - {b}: {d.mean():+.4f} F1, p={ttest_rel(sub[a], sub[b]).pvalue:.4f}, better in {(d > 0).sum()}/{len(d)}")
print("\nper seed, pooled, percent of oracle:")
for seed, sub in A.groupby("seed"):
    print(f"  seed {seed}: " + " | ".join(f"{c} {100 * sub[c].mean() / sub['oracle'].mean():.1f}" for c in ("greedy", "thr_raw", "thr_drop", "choppy_D", "choppy_DSHAPE")))
