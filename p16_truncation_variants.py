"""Screening of list-truncation variants on TREC DL 2019 and 2020 (exploratory, selection data).

All variants see only the deterministic scores of the re-ranker and are compared on the queries and
folds of ``p4_choppy_confirm``.  Two families are screened:

* Choppy with richer score-shape inputs (``DSHAPE+`` adds the per-query z-score, the min-max
  normalised score and the log rank; ``DSHAPE+BM25`` adds the first-stage score and rank);
* expected-F1 rules: a per-passage probability of relevance is fitted on the training queries
  (isotonic regression on the raw score, logistic regression or gradient boosting on the shape
  features) and the list is cut where the expected F1 under those probabilities is largest.

The collections used here are the ones on which variants are selected; a variant chosen from this
screening has to be confirmed on collections that were not used for the choice.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="1"); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--device", default="cuda"); ap.add_argument("--no-choppy", action="store_true")
A = ap.parse_args(); sys.argv = [sys.argv[0]]
import p4_choppy_confirm as P4  # noqa: E402

CH = P4.CH; CH.DEVICE = A.device
E, T = Path.home() / "replica_cohen" / "extras", Path.home() / "replica_cohen" / "bc-rag-app" / "results" / "ecir"
QRELS = {"dl19": T / "trecdl19" / "trecdl19_qrels.csv", "dl20": T / "trecdl20" / "bm25_pool" / "dl20_qrels.csv"}
N, REL, W = 200, 2, 5


def load(seed, name):
    """Per-query arrays in the order of the deterministic score: features, relevance, F1 curve."""
    suf = "" if seed == 1 else f"-s{seed}"; stem = E / f"bert-l2{suf}_dl{name[2:]}_B_head-only_Cohen_detD"
    cand = pd.read_csv(f"{stem}_candidates.csv", dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    kept, _, _ = P4.build(cand, np.load(f"{stem}_samples.npy").astype(np.float64), QRELS[name])
    qr = pd.read_csv(QRELS[name], dtype={"query_id": str, "doc_name": str}); Rq = qr[qr["rel"] >= REL].groupby("query_id").size()
    F, Y, C = [], [], []
    for q in kept:
        g = cand[cand["query_id"] == q]; det, rank = g["ce_deterministic"].to_numpy(float), g["cand_rank_bm25"].to_numpy(float)
        o = np.lexsort((rank, -det)); s, r, b = det[o], rank[o], g["bm25_score"].to_numpy(float)[o]
        gap = np.append(s[:-1] - s[1:], 0.0); local = np.array([s[max(0, i - W): i + W + 1].std() for i in range(N)])
        z = (s - s.mean()) / (s.std() + 1e-8); mm = (s - s.min()) / (s.max() - s.min() + 1e-8); lr = np.log1p(np.arange(N))
        F.append(np.column_stack([s, gap, s[0] - s, local, z, mm, lr, b, r]))
        y = (g["rel"].to_numpy()[o] >= REL).astype(float); Y.append(y); C.append(CH.f1_curve(y, int(Rq[q])))
    return np.array(kept), np.stack(F), np.stack(Y), np.stack(C)


COLS = {"D": [0], "DSHAPE": [0, 1, 2, 3], "DSHAPE+": [0, 1, 2, 3, 4, 5, 6], "DSHAPE+BM25": [0, 1, 2, 3, 4, 5, 6, 7, 8]}
PROB = {"EF1-iso(score)": ([0], "iso"), "EF1-logit(shape)": ([0, 1, 2, 3, 4, 5, 6], "logit"), "EF1-gbm(shape)": ([0, 1, 2, 3, 4, 5, 6], "gbm"),
        "EF1-gbm(shape+bm25)": ([0, 1, 2, 3, 4, 5, 6, 7, 8], "gbm")}


def expected_f1_cut(p):
    """Cut that maximises 2 * sum_{i<=k} p_i / (k + sum_i p_i), the plug-in expected F1."""
    return (2 * np.cumsum(p, 1) / (np.arange(1, p.shape[1] + 1)[None] + p.sum(1, keepdims=True))).argmax(1)


def fit_prob(kind, Xtr, ytr, Xte):
    if kind == "iso":
        return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(Xtr[:, 0], ytr).predict(Xte[:, 0])
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) if kind == "logit" else HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)
    return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]


rows = []
for seed in [int(s) for s in A.seeds.split(",")]:
    for name in ("dl19", "dl20"):
        qids, F, Y, C = load(seed, name); nq = len(qids); t0 = time.time()
        names = ["greedy"] + list(PROB) + ([] if A.no_choppy else list(COLS))
        f1 = {v: np.zeros((A.reps, nq)) for v in names}
        for rep in range(A.reps):
            fold = np.random.RandomState(rep).permutation(nq) % 5
            for k in range(5):
                tr, te = fold != k, fold == k; pick = np.arange(te.sum())
                f1["greedy"][rep, te] = C[te, C[tr].mean(0).argmax()]
                for v, (cols, kind) in PROB.items():
                    p = fit_prob(kind, F[tr][:, :, cols].reshape(-1, len(cols)), Y[tr].ravel(), F[te][:, :, cols].reshape(-1, len(cols))).reshape(te.sum(), N)
                    f1[v][rep, te] = C[te][pick, expected_f1_cut(p)]
                if not A.no_choppy:
                    for v, cols in COLS.items():
                        cut, _ = CH.train_predict(F[tr][:, :, cols], C[tr], F[te][:, :, cols], seed=1000 * rep + k, epochs=A.epochs)
                        f1[v][rep, te] = C[te][pick, cut]
        print(f"seed {seed} {name}: {nq} queries, {time.time() - t0:.0f} s", flush=True)
        rows.append(pd.DataFrame({"collection": name, "seed": seed, "query_id": qids, "oracle": C.max(1), "fixed20": C[:, 19], **{v: f1[v].mean(0) for v in names}}))
R = pd.concat(rows, ignore_index=True); R.to_csv(P4.OUT / f"p16_variants_seeds-{A.seeds.replace(',', '-')}_perquery.csv", index=False)
M = R.groupby(["collection", "query_id"]).mean(numeric_only=True).drop(columns="seed").reset_index()
vs = [c for c in M.columns if c not in ("collection", "query_id", "oracle")]
for label, sub in [("dl19", M[M.collection == "dl19"]), ("dl20", M[M.collection == "dl20"]), ("pooled", M)]:
    print(f"\n== {label}: {len(sub)} queries; percent of oracle | difference to greedy-k (F1, p, queries better) ==")
    for v in vs:
        d = sub[v] - sub["greedy"]
        tail = "" if v == "greedy" else f" | {d.mean():+.4f} p={ttest_rel(sub[v], sub['greedy']).pvalue:.3f} {(d > 0).sum()}/{len(d)}"
        print(f"  {v:22s} {100 * sub[v].mean() / sub['oracle'].mean():6.2f} %{tail}")
