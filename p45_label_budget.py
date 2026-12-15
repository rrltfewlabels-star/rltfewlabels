"""How many labelled queries are needed, and how often a single draw misleads (descriptive).

For n = 5, 10, 20 and 40 labelled queries, 200 random draws per collection: percent of the oracle F1 of
fixed depth, the margin rule and the range rule (macro-average over the 15 units), and the share of
draws in which the rule fitted on that draw does better than the fixed depth fitted on the same draw
(mean F1 over the unlabelled queries of the collection).  Collections with fewer than n + 20 queries are
left out for that n.  Same data and protocol as p30.

Usage: python p45_label_budget.py
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

H = Path.home() / "replica_cohen"; N, DRAWS, NS = 200, 200, (5, 10, 20, 40)
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]
RERANKERS = [("BERT-L2", "out"), ("MiniLM-L6", "out_minilm6"), ("bge-reranker-base", "out_bgebase")]


def load(path):
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, C = [], []
    for _, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            hits = np.cumsum(y); S.append(det[o]); C.append(2 * hits / (np.arange(1, N + 1) + y.sum()))
    return np.stack(S), np.stack(C)


def fit(V, C):
    T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1); return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def one(arg):
    label, outdir = arg; rows = []
    for conf, root, prefix in SETS:
        for path in sorted((H / root / outdir).glob("*_s1_candidates.csv")):
            name = path.name.split("_s1_")[0]; S, C = load(path); nq = len(S); V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}
            for n in NS:
                if nq < n + 20:
                    continue
                m = {r: [] for r in ("fixed", "margin", "range")}
                for d in range(DRAWS):
                    perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:n], perm[n:]; m["fixed"].append(C[te, C[tr].mean(0).argmax()].mean())
                    for r in V:
                        m[r].append(C[te, np.maximum((V[r][te] >= fit(V[r][tr], C[tr])).sum(1), 1) - 1].mean())
                m = {r: np.array(v) for r, v in m.items()}
                rows.append({"reranker": label, "unit": prefix.rstrip("-") if prefix and name.startswith(prefix) else name, "collection": name, "n": n, "oracle": C.max(1).mean(), **{r: v.mean() for r, v in m.items()},
                             "win_margin": (m["margin"] > m["fixed"]).mean(), "win_range": (m["range"] > m["fixed"]).mean(), "sd_fixed": m["fixed"].std(), "sd_range": m["range"].std()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with Pool(3) as pool:
        R = pd.concat(pool.map(one, RERANKERS), ignore_index=True)
    R.to_csv(Path(__file__).resolve().parent / "out" / "p45_label_budget.csv", index=False)
    for label, _ in RERANKERS:
        print(f"\n=== {label} ===\n   n units | percent of oracle: fixed margin range | share of draws where the rule beats fixed depth: margin range | sd over draws of the mean F1: fixed range")
        for n in NS:
            g = R[(R.reranker == label) & (R.n == n)].groupby("unit")[["oracle", "fixed", "margin", "range", "win_margin", "win_range", "sd_fixed", "sd_range"]].mean()
            p = (100 * g[["fixed", "margin", "range"]].div(g["oracle"], axis=0)).mean()
            print(f"{n:4d} {len(g):5d} | {p['fixed']:6.1f} {p['margin']:6.1f} {p['range']:6.1f} | {g['win_margin'].mean():6.2f} {g['win_range'].mean():6.2f} | {g['sd_fixed'].mean():.4f} {g['sd_range'].mean():.4f}")
