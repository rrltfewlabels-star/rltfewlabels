"""Two score-distribution baselines from other authors on the three confirmation sets (descriptive).

Surprise (Bahri et al., arXiv 2010.09797, Algorithm 1).  Scores in ascending order; the largest scores
are dropped while the Cramer-von-Mises statistic of a generalised Pareto fit to the excesses decreases,
then the lower cut is raised while it decreases; a generalised Pareto distribution is fitted to the
remaining excesses by maximum likelihood with a non-negative shape (infinite support, the constraint
the paper writes as c <= 0 in its sign convention) and every score is replaced by
-log(1 - cdf(score - u)), zero below the cut u.  The list is truncated by a threshold on that surprise
score; here the threshold is fitted on the labelled queries exactly like the other thresholds.

Tail-Aware Adaptive-k (Song et al., arXiv 2606.11907, Algorithm 1), no labels.  Min-max normalised
score curve against rank / N, knee = argmax (y_i - x_i), window of ceil(sqrt(N log N)) ranks on each
side; for each candidate k in the window with at least five passages below it, a generalised Pareto
distribution is fitted to the reflected exceedances s_k - s_i (i > k) and its Cramer-von-Mises
statistic computed; k* is the candidate with the smallest statistic.  The paper does not state the
base of the logarithm (natural is used), whether the location is estimated (fixed at s_k here) nor a
shape constraint (none is imposed here); these choices are ours.

The Cramer-von-Mises statistic is the usual discrete form, sum_i (G(e_(i)) - (2i - 1) / 2m)^2 + 1 / 12m.
Same protocol as p30: 10 labelled queries, 200 draws, R = relevant passages among the candidates.

The per-query results are cached per collection in ~/replica_cohen/p31_cache, so an interrupted run resumes.

Usage: python p31_evt_baselines.py [--limit QUERIES_PER_COLLECTION]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

H = Path.home() / "replica_cohen"; N, DRAWS, NL, BOOT, NMIN = 200, 200, 10, 10000, 5
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]
RERANKERS = [("BERT-L2", "out"), ("MiniLM-L6", "out_minilm6"), ("bge-reranker-base", "out_bgebase")]
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); A = ap.parse_args()


def gpd_fit(e, nonneg):
    """Maximum-likelihood generalised Pareto fit (location 0) to the positive excesses e; returns shape, scale."""
    e = e[e > 0]
    if len(e) < 3:
        return 0.0, max(float(e.mean()) if len(e) else 1e-6, 1e-9)
    m = e.mean(); mx = e.max()

    def nll(w):
        xi, sig = w[0], np.exp(w[1]); z = 1 + xi * e / sig
        if z.min() <= 1e-12:
            return 1e12
        return len(e) * w[1] + (np.sum(e) / sig if abs(xi) < 1e-9 else (1 + 1 / xi) * np.sum(np.log(z)))
    best = None
    for xi0 in ((0.1,) if nonneg else (0.1, -0.2)):
        r = minimize(nll, np.array([xi0, np.log(m * (1 if xi0 > 0 else 1.5) + 1e-12)]), method="L-BFGS-B",
                     bounds=[(0.0 if nonneg else -5.0, 5.0), (np.log(mx * 1e-4 + 1e-12), np.log(mx * 1e3 + 1e-9))])
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(np.exp(best.x[1]))


def gpd_cdf(e, xi, sig):
    e = np.maximum(e, 0.0)
    if abs(xi) < 1e-9:
        return 1 - np.exp(-e / sig)
    return 1 - np.maximum(1 + xi * e / sig, 0.0) ** (-1 / xi)


def cvm(e, nonneg):
    """Cramer-von-Mises statistic of the generalised Pareto fit to the ascending excesses e."""
    m = len(e); xi, sig = gpd_fit(e, nonneg); return float(np.sum((gpd_cdf(e, xi, sig) - (2 * np.arange(1, m + 1) - 1) / (2 * m)) ** 2) + 1 / (12 * m))


def surprise(desc):
    """Surprise score of every passage (same order as the input, which is descending in score)."""
    s = desc[::-1]; n = len(s); i, j = 0, n; cur = cvm(s[i:j] - s[i], True)
    while j - 1 - i >= NMIN:
        nxt = cvm(s[i:j - 1] - s[i], True)
        if nxt >= cur:
            break
        j -= 1; cur = nxt
    while j - (i + 1) >= NMIN:
        nxt = cvm(s[i + 1:j] - s[i + 1], True)
        if nxt >= cur:
            break
        i += 1; cur = nxt
    xi, sig = gpd_fit(s[i:j] - s[i], True); out = np.zeros(n)
    out[i:] = -np.log(np.maximum(1 - gpd_cdf(s[i:] - s[i], xi, sig), 1e-300)); return out[::-1]


def taa_k(desc):
    """Number of passages kept by Tail-Aware Adaptive-k."""
    n = len(desc); y = (desc - desc[-1]) / (desc[0] - desc[-1] + 1e-12); x = np.arange(1, n + 1) / n
    knee = int(np.argmax(y - x)) + 1; delta = int(np.ceil(np.sqrt(n * np.log(n)))); best, kbest = np.inf, knee
    for k in range(max(1, knee - delta), min(n, knee + delta) + 1):
        if n - k >= NMIN:
            v = cvm(np.sort(desc[k - 1] - desc[k:]), False)
            if v < best:
                best, kbest = v, k
    return kbest


def per_query(desc):
    return surprise(desc), taa_k(desc)


def load(path):
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, C = [], []
    for _, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            hits = np.cumsum(y); S.append(det[o]); C.append(2 * hits / (np.arange(1, N + 1) + y.sum()))
    S, C = np.stack(S), np.stack(C)
    if A.limit and len(S) > A.limit:
        keep = np.sort(np.random.RandomState(0).permutation(len(S))[:A.limit]); S, C = S[keep], C[keep]
    return S, C


def fit(V, C):
    T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)
    return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def few_label(V, C):
    nq = len(V); acc = np.zeros(nq); cnt = np.zeros(nq)
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1
        acc[te] += C[te, np.maximum((V[te] >= fit(V[tr], C[tr])).sum(1), 1) - 1]
    return acc / np.maximum(cnt, 1)


if __name__ == "__main__":
    CACHE = H / "p31_cache"; CACHE.mkdir(exist_ok=True); OUT = Path(__file__).resolve().parent / "out"; tag = f"_limit{A.limit}" if A.limit else ""
    with Pool(8) as pool:
        for label, outdir in RERANKERS:
            ref = pd.read_csv(OUT / f"p30_perquery_{outdir}.csv") if not A.limit else None; rows = []
            for conf, root, prefix in SETS:
                for path in sorted((H / root / outdir).glob("*_s1_candidates.csv")):
                    name = path.name.split("_s1_")[0]; S, C = load(path); cache = CACHE / f"{outdir}_{name}{tag}.npz"
                    if not cache.exists():
                        res = pool.map(per_query, list(S), chunksize=16); np.savez(cache, surprise=np.stack([r[0] for r in res]), k=np.array([r[1] for r in res]))
                    Z = np.load(cache); V = np.maximum.accumulate(Z["surprise"][:, ::-1], 1)[:, ::-1]; k = Z["k"]
                    rows.append(pd.DataFrame({"collection": name, "unit": prefix.rstrip("-") if prefix and name.startswith(prefix) else name, "conf": conf,
                                              "oracle": C.max(1), "surprise": few_label(V, C), "taa-k": C[np.arange(len(S)), k - 1], "taa_k_cut": k}))
                    print(f"  {label} {name}: {len(S)} queries, median TAA-k cut {int(np.median(k))}", flush=True)
            R = pd.concat(rows, ignore_index=True)
            if ref is not None:
                assert len(ref) == len(R) and np.allclose(ref["oracle"], R["oracle"]); R = pd.concat([R, ref[["fixed", "drop", "range", "maxgap", "adaptive-k"]]], axis=1)
            R.to_csv(OUT / f"p31_perquery_{outdir}{tag}.csv", index=False); cols = [c for c in ("adaptive-k", "maxgap", "taa-k", "surprise", "fixed", "drop", "range") if c in R]
            pu = R.groupby(["conf", "unit", "collection"], sort=False)[["oracle"] + cols].mean().groupby(level=["conf", "unit"], sort=False).mean(); pct = 100 * pu[cols].div(pu["oracle"], axis=0)
            print(f"\n=== {label}: percent of oracle F1 ({len(R)} queries) ===\n{'':28s}" + " ".join(f"{c:>10s}" for c in cols))
            for (conf, unit), v in pct.iterrows():
                print(f"{conf:6s}{unit:22s}" + " ".join(f"{x:10.1f}" for x in v))
            print(f"{'all':6s}{'macro-average':22s}" + " ".join(f"{x:10.1f}" for x in pct.mean(0)))
            if "range" in R:
                d = pu[cols].sub(pu["fixed"], axis=0)
                for a, b in (("range", "surprise"), ("drop", "surprise"), ("range", "taa-k"), ("surprise", "fixed"), ("taa-k", "fixed")):
                    x = pu[a] - pu[b]; print(f"  {a} - {b}: macro-average {x.mean():+.4f} F1, positive in {(x > 0).sum()}/{len(x)} units")
