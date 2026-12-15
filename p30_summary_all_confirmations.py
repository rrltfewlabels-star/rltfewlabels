"""One table over the three confirmation sets, with a top-score ratio rule added (descriptive).

Pools the collections of the three pre-specified confirmations (p22: six BEIR collections; p27: five
collections, the twelve CQADupStack forums counting as one; p28: four collections, the twelve BRIGHT
subsets counting as one) and reports, per re-ranker and with the same few-label protocol (10 labelled
queries, 200 draws, R = relevant passages among the 200 candidates), the percent of the oracle F1 of
every rule.  It adds one rule that the confirmations did not include, the ratio to the top score used
as a baseline in practice: keep the passages with sigmoid(s_i) >= alpha * sigmoid(s_1), alpha fitted
like the other thresholds.

Nothing here is a new confirmation: the collections have all been analysed before and the ratio rule
was added after seeing them.  The confirmatory statements are those of the three pre-specifications.

Usage: python p30_summary_all_confirmations.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

H = Path.home() / "replica_cohen"; N, DRAWS, NL, BOOT = 200, 200, 10, 10000
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]
RERANKERS = [("BERT-L2", "out"), ("MiniLM-L6", "out_minilm6"), ("bge-reranker-base", "out_bgebase")]
RULES = ("fixed", "raw", "ratio", "drop", "range")


def load(path):
    """Scores in ranked order and the F1 of every cut, for the queries with a relevant passage among the candidates."""
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, C = [], []
    for _, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            hits = np.cumsum(y); S.append(det[o]); C.append(2 * hits / (np.arange(1, N + 1) + y.sum()))
    return np.stack(S), np.stack(C)


def counts(V, t):
    return np.maximum((V >= t).sum(1), 1)


def fit(V, C):
    """Exact search: every observed value is a candidate; ties go to the larger threshold."""
    T = np.unique(V)[::-1]
    k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)
    return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def run(S, C):
    nq = len(S); idx = np.arange(nq); P = expit(S)
    V = {"raw": S, "drop": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8), "ratio": P / P[:, :1]}
    g = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)
    out = {"oracle": C.max(1), "maxgap": C[idx, g], "adaptive-k": C[idx, np.minimum(g + 5, N - 1)]}
    acc = {r: np.zeros(nq) for r in RULES}; cnt = np.zeros(nq)
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1
        acc["fixed"][te] += C[te, C[tr].mean(0).argmax()]
        for r in RULES[1:]:
            acc[r][te] += C[te, counts(V[r][te], fit(V[r][tr], C[tr])) - 1]
    for r in RULES:
        out[r] = acc[r] / np.maximum(cnt, 1)
    return pd.DataFrame(out)


def macro_test(R, a, b):
    """Macro-average over units of the mean difference, stratified bootstrap over queries (strata = collections)."""
    rng = np.random.RandomState(0); strata = [(g["unit"].iloc[0], g[a].to_numpy() - g[b].to_numpy()) for _, g in R.groupby("collection", sort=False)]
    units = sorted({u for u, _ in strata}); size = {u: sum(1 for v, _ in strata if v == u) for u in units}
    w = [1 / (len(units) * size[u]) for u, _ in strata]; obs = sum(wi * d.mean() for wi, (_, d) in zip(w, strata)); boot = np.zeros(BOOT)
    for wi, (_, d) in zip(w, strata):
        for i in range(0, BOOT, 500):
            boot[i:i + 500] += wi * d[rng.randint(0, len(d), (500, len(d)))].mean(1)
    p = max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
    pos = sum(np.mean([d.mean() for v, d in strata if v == u]) > 0 for u in units)
    return obs, np.percentile(boot, 2.5), np.percentile(boot, 97.5), p, pos, len(units)


cols = ["adaptive-k", "maxgap"] + list(RULES); summary = []
for label, outdir in RERANKERS:
    rows = []
    for conf, root, prefix in SETS:
        for path in sorted((H / root / outdir).glob("*_s1_candidates.csv")):
            name = path.name.split("_s1_")[0]; S, C = load(path); r = run(S, C)
            r.insert(0, "collection", name); r.insert(1, "unit", prefix.rstrip("-") if prefix and name.startswith(prefix) else name); r.insert(2, "conf", conf); rows.append(r)
    R = pd.concat(rows, ignore_index=True); R.to_csv(Path(__file__).resolve().parent / "out" / f"p30_perquery_{outdir}.csv", index=False)
    per_coll = R.groupby(["conf", "unit", "collection"], sort=False)[["oracle"] + cols].mean()
    per_unit = per_coll.groupby(level=["conf", "unit"], sort=False).mean(); pct = 100 * per_unit[cols].div(per_unit["oracle"], axis=0)
    print(f"\n=== {label}: percent of oracle F1, 10 labelled queries, {R['collection'].nunique()} collections in {len(pct)} units, {len(R)} queries ===")
    print(f"{'':6s}{'':22s}" + " ".join(f"{c:>10s}" for c in cols))
    for (conf, unit), v in pct.iterrows():
        print(f"{conf:6s}{unit:22s}" + " ".join(f"{x:10.1f}" for x in v))
    for conf in ("p22", "p27", "p28"):
        print(f"{conf:6s}{'macro-average':22s}" + " ".join(f"{x:10.1f}" for x in pct.loc[conf].mean(0)))
    print(f"{'all':6s}{'macro-average':22s}" + " ".join(f"{x:10.1f}" for x in pct.mean(0)))
    print(f"{'all':6s}{'units where best':22s}" + " ".join(f"{(pct.idxmax(1) == c).sum():10d}" for c in cols))
    print("macro-average difference in F1 over the units [95 % bootstrap interval], p, units with positive difference")
    for a, b in (("drop", "fixed"), ("range", "fixed"), ("ratio", "fixed"), ("drop", "ratio"), ("range", "ratio"), ("range", "drop"), ("range", "maxgap"), ("drop", "maxgap"), ("range", "adaptive-k")):
        o, lo, hi, p, pos, k = macro_test(R, a, b); print(f"  {a:5s} - {b:10s}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}, positive in {pos}/{k}")
        summary.append({"reranker": label, "a": a, "b": b, "diff": o, "lo": lo, "hi": hi, "p": p, "positive": pos, "units": k})
pd.DataFrame(summary).to_csv(Path(__file__).resolve().parent / "out" / "p30_summary_tests.csv", index=False)
