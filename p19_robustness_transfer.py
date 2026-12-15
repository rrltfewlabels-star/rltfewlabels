"""Robustness of the threshold-on-drop rule (exploratory, written after the p18 confirmation).

Two questions on the seven collections (TREC DL 2019 and 2020 plus five BEIR sets), seed 1:

* leave-one-collection-out transfer: the single parameter of each rule (drop threshold, raw-score
  threshold, fixed depth) is fitted on the queries of the other six collections and applied unchanged
  to the held-out one; the largest-gap rule has no parameter;
* sensitivity to the definition of relevance and of the total number of relevant passages R: the
  relevance grade that counts as relevant (``--rel``) and whether R counts every judged relevant
  passage or only those among the 200 candidates (``--r-in-pool``).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

N = 200
EX = Path.home() / "replica_cohen" / "extras"; ECIR = Path.home() / "replica_cohen" / "bc-rag-app" / "results" / "ecir"; OOD = Path.home() / "replica_cohen" / "ood"
SETS = {"dl19": (EX / "bert-l2_dl19_B_head-only_Cohen_detD_candidates.csv", ECIR / "trecdl19" / "trecdl19_qrels.csv"),
        "dl20": (EX / "bert-l2_dl20_B_head-only_Cohen_detD_candidates.csv", ECIR / "trecdl20" / "bm25_pool" / "dl20_qrels.csv"),
        **{n: (OOD / "out" / f"{n}_s1_candidates.csv", OOD / "pools" / n / "qrels.csv") for n in ("trec-covid", "scifact", "nfcorpus", "fiqa", "dbpedia-entity")}}
ap = argparse.ArgumentParser(); ap.add_argument("--rel", type=int, default=2); ap.add_argument("--r-in-pool", action="store_true")
A = ap.parse_args()


def load(cand_path, qrels_path):
    cand = pd.read_csv(cand_path, dtype={"query_id": str, "doc_name": str})
    qr = pd.read_csv(qrels_path, dtype={"query_id": str, "doc_name": str}); Rq = qr[qr["rel"] >= A.rel].groupby("query_id").size()
    S, C = [], []
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= A.rel).astype(float)
        if y.sum() == 0:
            continue
        hits = np.cumsum(y); R = y.sum() if A.r_in_pool else int(Rq[q])
        S.append(det[o]); C.append(np.where(hits > 0, 2 * hits / (np.arange(1, N + 1) + R), 0.0))
    return np.stack(S), np.stack(C)


def cut(V, t):
    return np.maximum((V >= t).sum(1), 1) - 1


def fit(V, C):
    grid = np.quantile(V, np.linspace(0.3, 0.999, 300)); idx = np.arange(len(V))
    return max(grid, key=lambda t: C[idx, cut(V, t)].mean())


D = {k: load(*v) for k, v in SETS.items()}
print(f"relevant = grade >= {A.rel}; R = {'relevant among the 200 candidates' if A.r_in_pool else 'all judged relevant'}")
print(f"{'held-out':16s} {'n':>5s} | percent of oracle: fixed(others) raw(others) drop(others) maxgap | drop - fixed: dF1, p | drop - maxgap: dF1, p")
rows = []
for name, (S, C) in D.items():
    So = np.concatenate([D[k][0] for k in D if k != name]); Co = np.concatenate([D[k][1] for k in D if k != name])
    # every training collection weighs by its number of queries
    idx = np.arange(len(S)); kf = int(Co.mean(0).argmax())
    f = {"fixed": C[:, kf], "raw": C[idx, cut(S, fit(So, Co))], "drop": C[idx, cut(-(S[:, :1] - S), fit(-(So[:, :1] - So), Co))],
         "maxgap": C[idx, (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)], "oracle": C.max(1)}
    o = f["oracle"].mean(); t1, t2 = ttest_rel(f["drop"], f["fixed"]).pvalue, ttest_rel(f["drop"], f["maxgap"]).pvalue
    print(f"{name:16s} {len(S):5d} | {100 * f['fixed'].mean() / o:6.1f} (k={kf + 1:3d}) {100 * f['raw'].mean() / o:6.1f} {100 * f['drop'].mean() / o:6.1f} {100 * f['maxgap'].mean() / o:6.1f} | "
          f"{(f['drop'] - f['fixed']).mean():+.4f}, p={t1:.4f} | {(f['drop'] - f['maxgap']).mean():+.4f}, p={t2:.4f}")
    rows.append(pd.DataFrame({"collection": name, **f}))
R = pd.concat(rows); o = R["oracle"].mean()
print(f"{'pooled':16s} {len(R):5d} | {100 * R['fixed'].mean() / o:6.1f}         {100 * R['raw'].mean() / o:6.1f} {100 * R['drop'].mean() / o:6.1f} {100 * R['maxgap'].mean() / o:6.1f} | "
      f"{(R['drop'] - R['fixed']).mean():+.4f}, p={ttest_rel(R['drop'], R['fixed']).pvalue:.4f} | {(R['drop'] - R['maxgap']).mean():+.4f}, p={ttest_rel(R['drop'], R['maxgap']).pvalue:.4f}")
m = R.groupby("collection").mean()
print("macro-average over collections, percent of oracle: " + " | ".join(f"{c} {100 * (m[c] / m['oracle']).mean():.1f}" for c in ("fixed", "raw", "drop", "maxgap")))
