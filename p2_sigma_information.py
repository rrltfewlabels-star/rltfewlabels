"""Does the MC-Dropout standard deviation carry information that the score does not?

Two pre-specified checks on the released per-document scores (plan in p2_PREESPECIFICACION.md):
A. how much of sigma is predictable from the mean score alone (out-of-sample R squared);
B. whether dividing the score margin by the pairwise uncertainty, as the MC-Dropout pairwise
   probability does, ranks correctly and incorrectly ordered pairs better than the margin alone.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, ttest_1samp

HERE = Path(__file__).resolve().parent
TD = HERE.parent / "bc-rag-cohen-repro-pakdd2027" / "results" / "ecir" / "trecdl19"
OUT = HERE / "out"
MIN_PER_CLASS = 5


def auroc(score, positive):
    """Probability that a positive item has a higher score than a negative one (ties count one half)."""
    r = rankdata(score); n1 = positive.sum(); n0 = len(score) - n1
    return (r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def redundancy(cand):
    """Out-of-sample R squared of sigma given the mean, with a 50-bin conditional mean fitted on half the queries."""
    rng = np.random.RandomState(42); qs = cand["query_id"].unique(); r2 = []
    for _ in range(20):
        perm = rng.permutation(qs); fit = cand["query_id"].isin(perm[: len(qs) // 2]).to_numpy()
        mu, sd = cand["ce_mu"].to_numpy(), cand["ce_sigma"].to_numpy()
        edges = np.quantile(mu[fit], np.linspace(0, 1, 51)); edges[0], edges[-1] = -np.inf, np.inf
        b = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, 49)
        means = np.array([sd[fit & (b == k)].mean() if (fit & (b == k)).any() else sd[fit].mean() for k in range(50)])
        res = sd[~fit] - means[b[~fit]]
        r2.append(1 - res.var() / sd[~fit].var())
    return float(np.mean(r2))


def per_query_auroc(cand, judged_only):
    rows = []
    for q, g in cand.groupby("query_id", sort=False):
        if judged_only:
            g = g[g["judged"] == 1]
        rel = g["rel"].to_numpy() >= 2
        if rel.sum() == 0 or (~rel).sum() == 0:
            continue
        s, mu, sd = (g[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma"))
        i, j = np.repeat(np.flatnonzero(rel), (~rel).sum()), np.tile(np.flatnonzero(~rel), rel.sum())
        correct = mu[i] > mu[j]
        if correct.sum() < MIN_PER_CLASS or (~correct).sum() < MIN_PER_CLASS:
            continue
        den = np.sqrt(sd[i] ** 2 + sd[j] ** 2)
        rows.append({"query_id": q, "n_pairs": len(i), "error_rate": float((~correct).mean()),
                     "auroc_margin": auroc(np.abs(s[i] - s[j]), correct),
                     "auroc_ratio": auroc(np.abs(mu[i] - mu[j]) / den, correct),
                     "auroc_sigma_only": auroc(-den, correct)})
    return pd.DataFrame(rows)


def main():
    out, red = [], []
    for f in sorted(TD.glob("cohen-bert-*-B-self*")):
        cand = pd.read_csv(f / "trecdl19_crossenc_candidates.csv", dtype={"query_id": str})
        arch = "L2" if "-l2-" in f.name else "L4"
        red.append({"arch": arch, "folder": f.name, "spearman_mu_sigma": float(spearmanr(cand["ce_mu"], cand["ce_sigma"]).statistic),
                    "r2_sigma_given_mu": redundancy(cand)})
        for judged in (True, False):
            t = per_query_auroc(cand, judged); t["arch"] = arch; t["folder"] = f.name
            t["pairs"] = "judged" if judged else "top200"; out.append(t)
    red, out = pd.DataFrame(red), pd.concat(out, ignore_index=True)
    out.to_csv(OUT / "p2_auroc_perquery.csv", index=False); red.to_csv(OUT / "p2_redundancy.csv", index=False)
    pd.set_option("display.width", 220)
    print("== A. Redundancy of sigma given the mean score (per seed) ==")
    print(red.round(3).to_string(index=False))
    print("\n== B. AUROC for detecting mis-ordered pairs (mean over queries and seeds) ==")
    rng = np.random.default_rng(42)
    for (arch, pairs), g in out.groupby(["arch", "pairs"]):
        n_seed = g.groupby("query_id")["folder"].nunique()
        keep = n_seed[n_seed == g["folder"].nunique()].index            # queries usable in every seed
        m = g[g["query_id"].isin(keep)].groupby("query_id")[["auroc_margin", "auroc_ratio", "auroc_sigma_only", "error_rate"]].mean()
        d = (m["auroc_ratio"] - m["auroc_margin"]).to_numpy()
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        print(f"  {arch} {pairs:7s} queries {len(m):2d} | error rate {m['error_rate'].mean():.3f} | margin {m['auroc_margin'].mean():.4f} | "
              f"Cohen ratio {m['auroc_ratio'].mean():.4f} | sigma only {m['auroc_sigma_only'].mean():.4f} | "
              f"ratio - margin {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}; {np.percentile(bs, 97.5):+.4f}] "
              f"p={ttest_1samp(d, 0).pvalue:.3f} | ratio better in {(d > 0).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
