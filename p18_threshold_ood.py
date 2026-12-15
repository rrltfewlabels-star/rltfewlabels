"""Confirmation of the threshold-on-drop truncation rule on out-of-domain collections.

Implements ``p18_PREESPECIFICACION.md``: one-parameter cut-off rules cross-validated within each BEIR
collection, plus the zero-shot transfer of the parameters fitted on TREC DL 2019 and 2020.

Usage: python p18_threshold_ood.py --ood <dir with <collection>_s1_candidates.csv> --pools <dir with <collection>/qrels.csv>
       python p18_threshold_ood.py --selfcheck      (reproduces the seed-1 TREC DL numbers of p17)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_1samp, ttest_rel

N, REL, REPS = 200, 2, 10
EX = Path.home() / "replica_cohen" / "extras"
ECIR = Path.home() / "replica_cohen" / "bc-rag-app" / "results" / "ecir"
DL = {"dl19": (EX / "bert-l2_dl19_B_head-only_Cohen_detD_candidates.csv", ECIR / "trecdl19" / "trecdl19_qrels.csv"),
      "dl20": (EX / "bert-l2_dl20_B_head-only_Cohen_detD_candidates.csv", ECIR / "trecdl20" / "bm25_pool" / "dl20_qrels.csv")}
BEIR = ["trec-covid", "scifact", "nfcorpus", "fiqa", "dbpedia-entity"]


def load(cand_path, qrels_path):
    """Scores in ranked order and F1 curve of every query with a relevant passage among its candidates."""
    cand = pd.read_csv(cand_path, dtype={"query_id": str, "doc_name": str})
    qr = pd.read_csv(qrels_path, dtype={"query_id": str, "doc_name": str}); Rq = qr[qr["rel"] >= REL].groupby("query_id").size()
    qids, S, C = [], [], []
    for q, g in cand.groupby("query_id", sort=False):
        assert len(g) == N
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= REL).astype(float)
        if y.sum() == 0:
            continue
        hits = np.cumsum(y); qids.append(q); S.append(det[o]); C.append(np.where(hits > 0, 2 * hits / (np.arange(1, N + 1) + int(Rq[q])), 0.0))
    return np.array(qids), np.stack(S), np.stack(C)


def views(S):
    return {"thr_raw": S, "thr_drop": -(S[:, :1] - S)}


def cut(V, t):
    return np.maximum((V >= t).sum(1), 1) - 1


def fit(V, C):
    grid = np.quantile(V, np.linspace(0.3, 0.999, 300)); idx = np.arange(len(V))
    return max(grid, key=lambda t: C[idx, cut(V, t)].mean())


def cross_validated(S, C):
    nq = len(S); V = views(S); idx = np.arange(nq); f1 = {v: np.zeros((REPS, nq)) for v in list(V) + ["greedy"]}
    for rep in range(REPS):
        fold = np.random.RandomState(rep).permutation(nq) % 5
        for k in range(5):
            tr, te = fold != k, fold == k
            f1["greedy"][rep, te] = C[te, C[tr].mean(0).argmax()]
            for v, M in V.items():
                f1[v][rep, te] = C[te][np.arange(te.sum()), cut(M[te], fit(M[tr], C[tr]))]
    gap = np.append(S[:, :-1] - S[:, 1:], np.zeros((nq, 1)), 1)
    return {**{v: a.mean(0) for v, a in f1.items()}, "fixed20": C[:, 19], "maxgap": C[idx, gap[:, :180].argmax(1)], "oracle": C.max(1)}


def line(a, b, sub):
    d = sub[a] - sub[b]
    return f"{a} - {b}: {d.mean():+.4f} F1, p={ttest_rel(sub[a], sub[b]).pvalue:.4f}, better {(d > 0).sum()}/{len(d)}, worse {(d < 0).sum()}"


def report(R, label):
    cols = ["fixed20", "greedy", "maxgap", "thr_raw", "thr_drop"] + [c for c in ("zs_greedy", "zs_drop") if c in R]
    print(f"\n== {label}: {len(R)} queries; percent of oracle (mean oracle F1 {R['oracle'].mean():.3f}) ==")
    print("  " + " | ".join(f"{c} {100 * R[c].mean() / R['oracle'].mean():.1f}" for c in cols))
    for a, b in [("thr_drop", "greedy"), ("thr_drop", "thr_raw"), ("thr_drop", "fixed20"), ("thr_drop", "maxgap")] + ([("zs_drop", "zs_greedy"), ("zs_drop", "greedy")] if "zs_drop" in R else []):
        print("  " + line(a, b, R))


ap = argparse.ArgumentParser(); ap.add_argument("--ood"); ap.add_argument("--pools"); ap.add_argument("--selfcheck", action="store_true")
A = ap.parse_args()
dl = {k: load(*v) for k, v in DL.items()}
if A.selfcheck:
    for k, (q, S, C) in dl.items():
        report(pd.DataFrame({"collection": k, "query_id": q, **cross_validated(S, C)}), k + " (seed 1; selection data)")
    raise SystemExit
S0, C0 = np.concatenate([dl[k][1] for k in dl]), np.concatenate([dl[k][2] for k in dl])
delta, kfix = fit(views(S0)["thr_drop"], C0), int(C0.mean(0).argmax())
print(f"zero-shot parameters from TREC DL 2019 + 2020 ({len(S0)} queries): drop threshold {-delta:.3f}, fixed depth {kfix + 1}")
rows = []
for name in BEIR:
    q, S, C = load(Path(A.ood) / f"{name}_s1_candidates.csv", Path(A.pools) / name / "qrels.csv")
    r = cross_validated(S, C); r["zs_drop"] = C[np.arange(len(S)), cut(views(S)["thr_drop"], delta)]; r["zs_greedy"] = C[:, kfix]
    rows.append(pd.DataFrame({"collection": name, "query_id": q, **r})); report(rows[-1], name)
R = pd.concat(rows, ignore_index=True); R.to_csv(Path(__file__).resolve().parent / "out" / "p18_threshold_ood_perquery.csv", index=False)
report(R, "PRIMARY: five collections pooled")
# secondary summaries required by the pre-specification (Holm over the five per-collection tests) and
# two robustness summaries added after an independent audit (macro-average and sign test)
d = R["thr_drop"] - R["greedy"]; per = R.assign(d=d).groupby("collection", sort=False)
pv = per.apply(lambda g: ttest_rel(g["thr_drop"], g["greedy"]).pvalue, include_groups=False)
order = pv.sort_values().index; holm, run = {}, 0.0
for i, c in enumerate(order):
    run = max(run, min(1.0, (len(order) - i) * pv[c])); holm[c] = run
print("\nthr_drop - greedy per collection: mean difference, p, Holm p, queries better/worse")
for c, g in per:
    print(f"  {c:16s} {g['d'].mean():+.4f}  p={pv[c]:.4f}  Holm={holm[c]:.4f}  {(g['d'] > 0).sum()}/{(g['d'] < 0).sum()}")
macro = per["d"].mean()
print(f"macro-average of the five collection means: {macro.mean():+.4f}, positive in {(macro > 0).sum()}/5, t-test over collections p={ttest_1samp(macro, 0).pvalue:.3f}")
print(f"sign test over all queries (ties dropped): better {(d > 0).sum()}, worse {(d < 0).sum()}, ties {(d == 0).sum()}, p={binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue:.2e}")
