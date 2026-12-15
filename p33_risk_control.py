"""Truncation with a guarantee on the missed relevant passages (conformal risk control; exploratory).

Loss of a cut for a query: the fraction of the relevant passages among the 200 candidates that are not
delivered (one minus recall).  For every rule the loss does not increase when the threshold is relaxed,
so conformal risk control (Angelopoulos et al., 2024) applies: with n labelled queries the threshold is
the strictest one whose empirical risk R_n satisfies n / (n + 1) * R_n + 1 / (n + 1) <= alpha, and the
expected loss on a new exchangeable query is then at most alpha.  If no threshold qualifies the whole
list is delivered.

The guarantee holds for any rule; what differs is the price, the number of passages delivered.  For
n in {10, 20, 50, 100} and alpha in {0.1, 0.2, 0.3} the script reports, per re-ranker and averaged over
the collections with enough queries, the realised risk on the unlabelled queries (to be compared with
alpha) and the mean number of passages delivered by fixed depth, the raw threshold, the margin rule
and the range rule.  200 random draws of the labelled queries.

All the collections were already used for selection, so this is a description, not a confirmation.

Usage: python p33_risk_control.py
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

H = Path.home() / "replica_cohen"; N, DRAWS = 200, 200
NS, ALPHAS, RULES = (10, 20, 50, 100), (0.1, 0.2, 0.3), ("fixed", "raw", "drop", "range")
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]
RERANKERS = [("BERT-L2", "out"), ("MiniLM-L6", "out_minilm6"), ("bge-reranker-base", "out_bgebase")]


def load(path):
    """Scores in ranked order and the loss (1 - recall among the candidates) of every cut."""
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, L = [], []
    for _, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            S.append(det[o]); L.append(1 - np.cumsum(y) / y.sum())
    return np.stack(S), np.stack(L)


def calibrate(V, L, alphas):
    """Strictest threshold per alpha that passes the conformal risk control bound (-inf: deliver everything)."""
    n = len(V); T = np.unique(V)[::-1]                                   # from strict to permissive
    k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)
    bound = n / (n + 1) * np.take_along_axis(L, k - 1, 1).mean(0) + 1 / (n + 1)
    return [T[np.argmax(bound <= a)] if (bound <= a).any() else -np.inf for a in alphas]


def run(S, L):
    nq = len(S); rank = -np.tile(np.arange(1, N + 1, dtype=float), (nq, 1))
    V = {"fixed": rank, "raw": S, "drop": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}; rows = []
    for n in NS:
        if nq < n + 20:
            continue
        res = {(r, a): [[], []] for r in RULES for a in ALPHAS}
        for d in range(DRAWS):
            perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:n], perm[n:]
            for r in RULES:
                for a, t in zip(ALPHAS, calibrate(V[r][tr], L[tr], ALPHAS)):
                    k = np.maximum((V[r][te] >= t).sum(1), 1); res[(r, a)][0].append(L[te, k - 1].mean()); res[(r, a)][1].append(k.mean())
        rows += [{"n": n, "alpha": a, "rule": r, "risk": np.mean(v[0]), "risk_q95": np.percentile(v[0], 95), "k": np.mean(v[1])} for (r, a), v in res.items()]
    return pd.DataFrame(rows)


def one_reranker(arg):
    label, outdir = arg; rows = []
    for conf, root, prefix in SETS:
        for path in sorted((H / root / outdir).glob("*_s1_candidates.csv")):
            name = path.name.split("_s1_")[0]; r = run(*load(path))
            if len(r):
                r.insert(0, "collection", name); r.insert(1, "unit", prefix.rstrip("-") if prefix and name.startswith(prefix) else name); r.insert(2, "reranker", label); rows.append(r)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    with Pool(3) as pool:
        R = pd.concat(pool.map(one_reranker, RERANKERS), ignore_index=True)
    R.to_csv(Path(__file__).resolve().parent / "out" / "p33_risk_control.csv", index=False)
    U = R.groupby(["reranker", "n", "alpha", "rule", "unit"], sort=False)[["risk", "risk_q95", "k"]].mean().reset_index()
    for label, _ in RERANKERS:
        print(f"\n=== {label}: realised risk (target alpha) and mean passages delivered, macro-average over the units with enough queries ===")
        print(f"{'n':>4s} {'alpha':>5s} {'units':>5s} | " + " | ".join(f"{r + ' risk':>11s} {'k':>6s}" for r in RULES) + " | units where the rule delivers fewest")
        for n in NS:
            for a in ALPHAS:
                g = U[(U.reranker == label) & (U.n == n) & (U.alpha == a)]
                if not len(g):
                    continue
                m = g.groupby("rule", sort=False)[["risk", "k"]].mean(); w = g.pivot(index="unit", columns="rule", values="k")[list(RULES)].idxmin(1).value_counts()
                print(f"{n:4d} {a:5.1f} {g.unit.nunique():5d} | " + " | ".join(f"{m.loc[r, 'risk']:11.3f} {m.loc[r, 'k']:6.1f}" for r in RULES) + " | " + ", ".join(f"{r} {w.get(r, 0)}" for r in RULES))
        g = U[(U.reranker == label) & (U.n == 50) & (U.alpha == 0.2)].pivot(index="unit", columns="rule", values="k")[list(RULES)]
        print("passages delivered per unit at n = 50, alpha = 0.2\n" + g.round(1).to_string())
    worst = R.groupby(["reranker", "n", "alpha", "rule"])["risk"].max().reset_index(); worst["excess"] = worst["risk"] - worst["alpha"]
    print(f"\nlargest realised risk minus alpha over all collections, rules and settings (mean over draws): {worst['excess'].max():+.4f}")
