"""Robustness checks on the calibration (C3) and risk re-ranking (C2) results, from the released CSV files.

The script reads the per-document candidates of every BERT run on TREC DL 2019 and answers four
questions that the original analysis leaves open:

1. Does the ERCE comparison between the deterministic and the MC-Dropout model survive when the
   pairs are restricted to judged passages, instead of treating unjudged passages as non-relevant?
2. How many pairwise probabilities of the MC-Dropout model saturate at exactly 0 or 1?
3. Does any CVaR variant remain significant after a Holm correction over the per-seed tests?
4. Which differential entropy estimator does SciPy select for 150 samples?

Before producing new numbers, the script reproduces two published ERCE values and stops if they
do not match. Nothing is written inside the original artifact.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import differential_entropy, norm

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "bc-rag-cohen-repro-pakdd2027"
TD = REPO / "results" / "ecir" / "trecdl19"
OUT = HERE / "out"
N_BINS, N_SPLITS, SEED = 10, 20, 42


def erce(p, y, n_bins=N_BINS):
    """Expected ranking calibration error with equal-mass bins, as in the original artifact."""
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    total, used = 0.0, 0
    for m in range(n_bins):
        sel = idx == m
        if sel.any():
            used += 1
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(total), used


def build_pairs(cand, judged_only):
    """Ordered (relevant, non-relevant) pairs per query, each entering in both orders."""
    I, J, y, q, unj = [], [], [], [], []
    for qid, sub in cand.groupby("query_id", sort=False):
        if judged_only:
            sub = sub[sub["judged"] == 1]
        idx = sub.index.to_numpy()
        rel = sub["rel"].to_numpy()
        pos, neg = idx[rel >= 2], idx[rel < 2]
        if len(pos) == 0 or len(neg) == 0:
            continue
        a, b = np.repeat(pos, len(neg)), np.tile(neg, len(pos))
        I += [a, b]; J += [b, a]
        y += [np.ones(len(a)), np.zeros(len(a))]
        q += [np.full(2 * len(a), qid)]
        neg_unjudged = cand.loc[b, "judged"].to_numpy() == 0
        unj += [neg_unjudged, neg_unjudged]
    return tuple(np.concatenate(v) for v in (I, J, y, q, unj))


def p_det(d, T=1.0):
    return 1.0 / (1.0 + np.exp(-np.clip(d / T, -700, 700)))


def p_mc(z, T=1.0):
    return norm.cdf(z / T)


def fit_T(fn, x, y):
    """Temperature that minimises the binary negative log-likelihood."""
    def nll(logT):
        p = np.clip(fn(x, 10.0 ** logT), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return 10.0 ** minimize_scalar(nll, bounds=(-4, 2), method="bounded").x


def temperature_erce(d, z, y, q):
    """Mean held-out ERCE after temperature scaling, over query-level 50/50 splits."""
    rng = np.random.RandomState(SEED)
    qs = np.unique(q)
    res = {"det_T": [], "mc_T": [], "T_det": [], "T_mc": []}
    for _ in range(N_SPLITS):
        perm = rng.permutation(qs)
        fit = np.isin(q, perm[: len(qs) // 2]); ev = ~fit
        td, tm = fit_T(p_det, d[fit], y[fit]), fit_T(p_mc, z[fit], y[fit])
        res["det_T"].append(erce(p_det(d[ev], td), y[ev])[0])
        res["mc_T"].append(erce(p_mc(z[ev], tm), y[ev])[0])
        res["T_det"].append(td); res["T_mc"].append(tm)
    return {k: float(np.mean(v)) for k, v in res.items()}


def analyse(folder):
    cand = pd.read_csv(TD / folder / "trecdl19_crossenc_candidates.csv").reset_index(drop=True)
    s = cand["ce_deterministic"].to_numpy(float)
    mu, sd = cand["ce_mu"].to_numpy(float), cand["ce_sigma"].to_numpy(float)
    rows = []
    for judged_only in (False, True):
        I, J, y, q, unj = build_pairs(cand, judged_only)
        d = s[I] - s[J]
        z = (mu[I] - mu[J]) / np.maximum(np.sqrt(sd[I] ** 2 + sd[J] ** 2), np.finfo(float).eps)
        pm = p_mc(z)
        e_det, _ = erce(p_det(d), y)
        e_mc, bins_mc = erce(pm, y)
        row = {"folder": folder, "pairs": "judged" if judged_only else "top200", "n_pairs": len(y),
               "n_queries": len(np.unique(q)), "frac_unjudged_neg": float(unj.mean()),
               "erce_det": e_det, "erce_mc": e_mc, "mc_minus_det": e_mc - e_det,
               "mc_saturated": float(((pm == 0) | (pm == 1)).mean()), "mc_nonempty_bins": bins_mc,
               "median_abs_z": float(np.median(np.abs(z)))}
        row.update(temperature_erce(d, z, y, q))
        row["mcT_minus_detT"] = row["mc_T"] - row["det_T"]
        rows.append(row)
    return rows


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1.0)
    out = np.empty(m); out[order] = adj
    return out


def main():
    folders = sorted(f.name for f in TD.glob("cohen-bert-*") if f.is_dir())

    print("== GATE: reproduce published ERCE (cohen-bert-l2-B-vs-D, top-200 pairs) ==")
    pub = pd.read_csv(TD / "cohen-bert-l2-B-vs-D" / "erce_trecdl19.csv").set_index("variant")["erce"]
    first = analyse("cohen-bert-l2-B-vs-D")[0]
    for name, mine, ref in (("det", first["erce_det"], pub["deterministic"]), ("mc", first["erce_mc"], pub["mc"])):
        print(f"  {name}: mine {mine:.12f}  published {ref:.12f}  |diff| {abs(mine - ref):.1e}")
        if abs(mine - ref) > 1e-9:
            sys.exit("GATE FAILED: stop before producing new numbers")
    pubT = pd.read_csv(TD / "cohen-bert-l2-B-vs-D" / "erce_trecdl19_temperature.csv").set_index("variant")["erce_mean"]
    print(f"  det+T: mine {first['det_T']:.4f} published {pubT['deterministic_T']:.4f} | "
          f"mc+T: mine {first['mc_T']:.4f} published {pubT['mc_T']:.4f}  (splits drawn independently)")

    rows = [r for f in folders for r in analyse(f)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p1_erce_judged_saturation.csv", index=False)
    df["group"] = df["folder"].str.replace(r"-s\d$", "", regex=True)
    cols = ["frac_unjudged_neg", "erce_det", "erce_mc", "mc_minus_det", "mc_saturated", "mc_nonempty_bins",
            "det_T", "mc_T", "mcT_minus_detT", "T_det", "T_mc"]
    print("\n== ERCE by pair construction (mean over seeds; n = number of seeds) ==")
    g = df.groupby(["group", "pairs"])
    summ = g[cols].mean().round(4); summ.insert(0, "n", g.size()); summ.insert(1, "n_pairs", g["n_pairs"].first())
    summ["seeds_mc_worse"] = g["mc_minus_det"].apply(lambda v: int((v > 0).sum()))
    summ["seeds_mcT_worse"] = g["mcT_minus_detT"].apply(lambda v: int((v > 0).sum()))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(summ.to_string())

    print("\n== Holm correction over per-seed C2 tests (paired t on nDCG@200, variant vs deterministic) ==")
    recs = []
    for f in folders:
        t = pd.read_csv(TD / f / "ndcg_trecdl19.csv")
        t = t[t["ranking"].str.match(r"(cvar|gauss)_")]
        for _, r in t.iterrows():
            recs.append({"folder": f, "variant": r["ranking"], "delta": r["d_ndcg@200_vs_ce_deterministic"],
                         "p": r["ttest_p@200_vs_ce_deterministic"], "ci_high": r["ci_high@200_vs_ce_deterministic"]})
    c2 = pd.DataFrame(recs)
    c2["family"] = np.where(c2["folder"].str.contains("l2"), "BERT-L2 (B-vs-D + B-self)",
                            np.where(c2["folder"].str.contains("l4-B-self"), "BERT-L4 B-self", "BERT-L4 B-vs-D"))
    for fam, sub in c2.groupby("family"):
        adj = holm(sub["p"].to_numpy()); gain = sub["delta"].to_numpy() > 0
        print(f"  {fam}: tests {len(sub)} | raw p<0.05: gains {int(((sub['p'] < 0.05) & gain).sum())}, "
              f"losses {int(((sub['p'] < 0.05) & ~gain).sum())} | Holm p<0.05: gains {int(((adj < 0.05) & gain).sum())}, "
              f"losses {int(((adj < 0.05) & ~gain).sum())} | min Holm p {adj.min():.3f} | "
              f"max delta {sub['delta'].max():+.4f} | max CI upper {sub['ci_high'].max():+.4f}")
    c2["holm_p"] = c2.groupby("family")["p"].transform(lambda v: holm(v.to_numpy()))
    c2.to_csv(OUT / "p1_c2_tests.csv", index=False)

    print("\n== Differential entropy estimator selected by SciPy for n = 150 ==")
    x = np.random.RandomState(0).normal(size=150)
    auto = differential_entropy(x)
    for m in ("vasicek", "van es", "ebrahimi", "correa"):
        v = differential_entropy(x, method=m)
        print(f"  {m:9s} {v:.6f}  {'<- equals method=auto' if np.isclose(v, auto, atol=1e-12) else ''}")
    print(f"  auto      {auto:.6f}   (true entropy of N(0,1): {0.5 * np.log(2 * np.pi * np.e):.6f})")


if __name__ == "__main__":
    main()
