"""Two sensitivity checks of the analysis of Section 4.2 (implements p77_NOTA_2026-12-15.md; exploratory).

Check 1: share of queries whose best cut is one passage, and the slope of the score at the best cut on the top
score with and without them.  Check 2: the stored slope of the per-query shift against the advantage of the margin
rule over the fixed depth (as stored) and over a threshold on the raw score.

Usage: python p77_rq2_sensitivity.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

H = Path.home() / "replica_cohen"; HERE = Path(__file__).resolve().parent; N, FOLDS = 200, 5


def load(path, rel):
    """Scores in ranked order and 0/1 relevance of the queries with a relevant passage among the candidates."""
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, Y = [], []
    for _, g in cand.groupby("query_id", sort=False):
        if len(g) != N:
            continue
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= rel).astype(float)
        if y.sum() > 0:
            S.append(det[o]); Y.append(y)
    return np.stack(S), np.stack(Y)


def slope(x, y):
    b, _ = np.polyfit(x, y, 1); return b, np.corrcoef(x, y)[0, 1] ** 2


def analyse(name, path, rel):
    S, Y = load(path, rel); nq = len(S); C = 2 * np.cumsum(Y, 1) / (np.arange(1, N + 1) + Y.sum(1, keepdims=True)); rows = np.arange(nq)
    best = C.argmax(1); sc, top = S[rows, best], S[:, 0]; keep = best > 0
    b_all, r_all = slope(top, sc); b_ex, r_ex = slope(top[keep], sc[keep]) if keep.sum() > 2 else (np.nan, np.nan)
    fold = np.random.RandomState(0).permutation(nq) % FOLDS; f1 = {k: np.zeros(nq) for k in ("fixed", "margin", "raw")}
    cut = lambda M, t: np.maximum((M <= t).sum(1), 1) - 1
    for k in range(FOLDS):
        tr, te = fold != k, fold == k
        f1["fixed"][te] = C[te, C[tr].mean(0).argmax()]
        for rule, D, lo, hi in (("margin", S[:, :1] - S, 0.0, 0.7), ("raw", -S, 0.0, 0.7)):
            grid = np.quantile(D[tr], np.linspace(lo, hi, 300)); t = max(grid, key=lambda t: C[tr][np.arange(tr.sum()), cut(D[tr], t)].mean())
            f1[rule][te] = C[te][np.arange(te.sum()), cut(D[te], t)]
    orc = C.max(1).mean()
    return {"collection": name, "queries": nq, "share_k1": float((~keep).mean()), "slope_all": b_all, "r2_all": r_all, "n_without_k1": int(keep.sum()), "slope_without_k1": b_ex, "r2_without_k1": r_ex,
            "pct_fixed": 100 * f1["fixed"].mean() / orc, "pct_margin": 100 * f1["margin"].mean() / orc, "pct_raw": 100 * f1["raw"].mean() / orc}


for outdir, label in (("out", "BERT-L2"), ("out_minilm6", "MiniLM-L6"), ("out_bgebase", "bge-reranker-base")):
    sets = [("dl19", H / "extras" / "bert-l2_dl19_B_head-only_Cohen_detD_candidates.csv", 2), ("dl20", H / "extras" / "bert-l2_dl20_B_head-only_Cohen_detD_candidates.csv", 2)] if outdir == "out" else []
    for root in ("ood2", "ood3"):
        sets += [(p.name.split("_s1_")[0], p, 1) for p in sorted((H / root / outdir).glob("*_s1_candidates.csv"))]
    T = pd.DataFrame([analyse(*s) for s in sets]); old = pd.read_csv(HERE / "out" / f"p29_margin_derivation_{outdir}.csv").set_index("collection").loc[T.collection]
    gate = float(np.abs(T[["pct_fixed", "pct_margin"]].to_numpy() - old[["pct_fixed", "pct_margin"]].to_numpy()).max())
    T["shift_slope"] = old["shift_slope_on_s1"].to_numpy(); T["margin_minus_fixed"] = T.pct_margin - T.pct_fixed; T["margin_minus_raw"] = T.pct_margin - T.pct_raw
    print(f"\n{label}: {len(T)} collections; largest deviation of the recomputed fixed depth and margin from the stored csv: {gate:.6f}")
    print(T[["collection", "queries", "share_k1", "slope_all", "r2_all", "n_without_k1", "slope_without_k1", "r2_without_k1", "pct_fixed", "pct_raw", "pct_margin"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"share of queries whose best cut is one passage: median {T.share_k1.median():.2f}, range {T.share_k1.min():.2f} to {T.share_k1.max():.2f}")
    print(f"slope of the score at the best cut on the top score, median over collections: all queries {T.slope_all.median():.2f}, without those queries {T.slope_without_k1.median():.2f}")
    print(f"margin above raw in {(T.margin_minus_raw > 0).sum()} of {len(T)} collections, mean {T.margin_minus_raw.mean():+.2f}; raw above fixed in {(T.pct_raw > T.pct_fixed).sum()}")
    for col in ("margin_minus_fixed", "margin_minus_raw"):
        for x in ("shift_slope", "slope_all", "slope_without_k1"):
            r = spearmanr(T[x], T[col]); print(f"  Spearman of {x} with {col}: {r.statistic:+.2f} (p = {r.pvalue:.3f})")

print("\nFigure 3 (MiniLM-L6)")
for name, path in (("bioasq", H / "ood4" / "out_minilm6" / "bioasq_s1_candidates.csv"), ("trec-news", H / "ood3" / "out_minilm6" / "trec-news_s1_candidates.csv")):
    r = analyse(name, path, 1); print(f"{name}: {r['queries']} queries, best cut is one passage in {100 * r['share_k1']:.1f} %; slope {r['slope_all']:.2f} (R2 {r['r2_all']:.2f}) with all, {r['slope_without_k1']:.2f} (R2 {r['r2_without_k1']:.2f}) with the other {r['n_without_k1']}")
