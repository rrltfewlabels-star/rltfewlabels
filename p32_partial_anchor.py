"""Partial anchoring: threshold on s_i - beta * s_1 (exploratory).

The derivation checked in p29 says that the per-query shift of the scores follows the top score with a
slope of one, which gives the margin rule; the measured slope is below one (median 0.58 to 0.77).  A
slope beta gives the rule "keep the passages with s_i - beta * s_1 >= t": beta = 0 is the threshold on
the raw score and beta = 1 the margin rule.  The script compares, with the few-label protocol of p30
(10 labelled queries, 200 draws, R = relevant passages among the candidates):

* anchor(b): beta fixed at b for every collection, threshold fitted on the labelled queries;
* anchor(fit): beta chosen on a grid together with the threshold on the labelled queries;
* the ceiling of each family when the parameters are fitted on all the queries of the collection
  (grid of 400 thresholds).

All the collections were already used for selection, so nothing here is a confirmation.

Usage: python p32_partial_anchor.py
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

H = Path.home() / "replica_cohen"; N, DRAWS, NL, BOOT = 200, 200, 10, 10000
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]
RERANKERS = [("BERT-L2", "out"), ("MiniLM-L6", "out_minilm6"), ("bge-reranker-base", "out_bgebase")]
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


def load(path):
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, C = [], []
    for _, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            hits = np.cumsum(y); S.append(det[o]); C.append(2 * hits / (np.arange(1, N + 1) + y.sum()))
    return np.stack(S), np.stack(C)


def fit(V, C):
    """Best threshold (ties to the larger one) and the mean F1 it reaches on the fitting queries."""
    T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)
    m = np.take_along_axis(C, k - 1, 1).mean(0); return T[m.argmax()], m.max()


def ceiling_of(V, C):
    """Best mean F1 over a grid of 400 thresholds (quantiles of the values) fitted on all the queries."""
    best = 0.0
    for t in np.quantile(V, np.linspace(0.3, 1.0, 400)):
        best = max(best, apply(V, C, t).mean())
    return best


def apply(V, C, t):
    return C[np.arange(len(V)), np.maximum((V >= t).sum(1), 1) - 1]


def run(S, C):
    nq = len(S); V = {b: S - b * S[:, :1] for b in BETAS}; V["range"] = (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)
    names = [f"anchor({b})" for b in BETAS] + ["anchor(fit)", "range", "fixed"]; acc = {r: np.zeros(nq) for r in names}; cnt = np.zeros(nq); chosen = []
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1; best = (-1.0, None, None)
        for b in BETAS:
            t, m = fit(V[b][tr], C[tr]); acc[f"anchor({b})"][te] += apply(V[b][te], C[te], t)
            if m > best[0] + 1e-12:
                best = (m, b, t)
        acc["anchor(fit)"][te] += apply(V[best[1]][te], C[te], best[2]); chosen.append(best[1])
        acc["range"][te] += apply(V["range"][te], C[te], fit(V["range"][tr], C[tr])[0]); acc["fixed"][te] += C[te, C[tr].mean(0).argmax()]
    out = pd.DataFrame({r: acc[r] / np.maximum(cnt, 1) for r in names}); out["oracle"] = C.max(1)
    ceiling = {f"anchor({b})": ceiling_of(V[b], C) for b in BETAS}; ceiling["range"] = ceiling_of(V["range"], C)
    return out, ceiling, float(np.mean(chosen))


def macro_test(R, a, b):
    rng = np.random.RandomState(0); strata = [(g["unit"].iloc[0], g[a].to_numpy() - g[b].to_numpy()) for _, g in R.groupby("collection", sort=False)]
    units = sorted({u for u, _ in strata}); size = {u: sum(1 for v, _ in strata if v == u) for u in units}
    w = [1 / (len(units) * size[u]) for u, _ in strata]; obs = sum(wi * d.mean() for wi, (_, d) in zip(w, strata)); boot = np.zeros(BOOT)
    for wi, (_, d) in zip(w, strata):
        for i in range(0, BOOT, 500):
            boot[i:i + 500] += wi * d[rng.randint(0, len(d), (500, len(d)))].mean(1)
    p = max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
    return obs, np.percentile(boot, 2.5), np.percentile(boot, 97.5), p, sum(np.mean([d.mean() for v, d in strata if v == u]) > 0 for u in units), len(units)


def one_reranker(arg):
    label, outdir = arg; rows, ceil = [], []
    for conf, root, prefix in SETS:
        for path in sorted((H / root / outdir).glob("*_s1_candidates.csv")):
            name = path.name.split("_s1_")[0]; unit = prefix.rstrip("-") if prefix and name.startswith(prefix) else name; S, C = load(path); r, c, mb = run(S, C)
            r.insert(0, "collection", name); r.insert(1, "unit", unit); r.insert(2, "conf", conf); rows.append(r); ceil.append({"collection": name, "unit": unit, "conf": conf, "oracle": C.max(1).mean(), "mean_beta_chosen": mb, **c})
    R = pd.concat(rows, ignore_index=True); K = pd.DataFrame(ceil); cols = [c for c in R.columns if c not in ("collection", "unit", "conf", "oracle")]
    pu = R.groupby(["conf", "unit", "collection"], sort=False)[["oracle"] + cols].mean().groupby(level=["conf", "unit"], sort=False).mean(); pct = 100 * pu[cols].div(pu["oracle"], axis=0)
    lines = [f"\n=== {label}: percent of oracle F1, 10 labelled queries ===", f"{'':28s}" + " ".join(f"{c:>12s}" for c in cols)]
    lines += [f"{conf:6s}{unit:22s}" + " ".join(f"{x:12.1f}" for x in v) for (conf, unit), v in pct.iterrows()]
    lines.append(f"{'all':6s}{'macro-average':22s}" + " ".join(f"{x:12.1f}" for x in pct.mean(0)))
    for a, b in (("anchor(fit)", "anchor(1.0)"), ("anchor(0.75)", "anchor(1.0)"), ("anchor(0.5)", "anchor(1.0)"), ("anchor(fit)", "range"), ("anchor(0.75)", "range"), ("anchor(0.75)", "fixed")):
        o, lo, hi, p, pos, k = macro_test(R, a, b); lines.append(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}, positive in {pos}/{k}")
    kc = [c for c in K.columns if c.startswith("anchor(") or c == "range"]; ku = K.groupby(["conf", "unit"], sort=False)[["oracle", "mean_beta_chosen"] + kc].mean(); kp = 100 * ku[kc].div(ku["oracle"], axis=0)
    lines += ["ceiling: parameters fitted on all the queries of each collection (in sample), percent of oracle, and the beta with the highest ceiling", f"{'':28s}" + " ".join(f"{c:>12s}" for c in kc) + "    best beta   mean beta chosen with 10 labels"]
    bcols = [c for c in kc if c != "range"]
    lines += [f"{conf:6s}{unit:22s}" + " ".join(f"{x:12.1f}" for x in v) + f"    {v[bcols].idxmax():>12s}   {ku.loc[(conf, unit), 'mean_beta_chosen']:.2f}" for (conf, unit), v in kp.iterrows()]
    lines.append(f"{'all':6s}{'macro-average':22s}" + " ".join(f"{x:12.1f}" for x in kp.mean(0)))
    return "\n".join(lines)


if __name__ == "__main__":
    with Pool(3) as pool:
        for text in pool.map(one_reranker, RERANKERS):
            print(text, flush=True)
