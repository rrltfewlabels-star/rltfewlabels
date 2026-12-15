"""Extra experiments on the replicated BERT checkpoints: TREC DL 2020 and full-network MC-Dropout.

The script re-uses the original model code (imported unchanged) to load the trained checkpoints and
scores two pools, TREC DL 2019 and TREC DL 2020, under two sampling regimes: the head-only sampling
of Cohen et al. and dropout in every layer. Each run is analysed with the same functions as the
earlier checks (nDCG@200, CVaR re-ranking, ERCE with and without temperature, redundancy of the
uncertainty given the score, detection of mis-ordered pairs).

Usage: REPO_DIR=<repo> python extras_after_replica.py [--keys l2] [--selftest]
``--selftest`` runs only the analysis on the published candidates and checks it against published numbers.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import differential_entropy, norm, skew, ttest_rel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))     # analysis modules sit next to this file or one level up
import p1_erce_holm as P1  # noqa: E402
import p2_sigma_information as P2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--keys", default="l2")
ap.add_argument("--seeds", default="1")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--T", type=int, default=150)
A = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
REPO = Path(os.environ.get("REPO_DIR", "/content/bc-rag-app"))
EXTRA = REPO.parent / "extras"
ALPHAS = (0.75, 0.90, 0.95)


def ndcg_at(cand, score, qrels, k=200):
    """nDCG@k per query as trec_eval computes it: linear gain, log2 discount, ideal from all judgments."""
    out = {}
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    for q, g in cand.assign(_s=score).groupby("query_id", sort=False):
        o = np.lexsort((g["cand_rank_bm25"].to_numpy(), -g["_s"].to_numpy()))
        gains = g["rel"].to_numpy(float)[o][:k]
        ideal = np.sort(np.array(list(qrels[q].values()), float))[::-1][:k]
        idcg = (ideal * disc[: len(ideal)]).sum()
        out[q] = (gains * disc[: len(gains)]).sum() / idcg if idcg > 0 else 0.0
    return pd.Series(out)


def r2_given_mu(cand, values):
    """Out-of-sample R squared of a per-document statistic given the mean score (query-level splits)."""
    return P2.redundancy(cand.assign(ce_sigma=values))


def analyse(cand, qrels, samples=None):
    """All metrics for one run. ``cand`` needs ce_deterministic, ce_mu, ce_sigma, rel, judged, cand_rank_bm25."""
    res = {"n_queries": int(cand["query_id"].nunique()), "n_docs": len(cand)}
    s, mu, sd = (cand[c].to_numpy(float) for c in ("ce_deterministic", "ce_mu", "ce_sigma"))
    nd_det, nd_mu = ndcg_at(cand, s, qrels), ndcg_at(cand, mu, qrels)
    res.update({"ndcg200_det": float(nd_det.mean()), "ndcg200_mu": float(nd_mu.mean()),
                "c1_p_mu_vs_det": float(ttest_rel(nd_mu, nd_det).pvalue)})
    variants = {}
    for a in ALPHAS:
        kappa = norm.pdf(norm.ppf(a)) / (1 - a)
        variants[f"gauss_plus_{a}"], variants[f"gauss_minus_{a}"] = mu + kappa * sd, mu - kappa * sd
        if samples is not None:
            k = int(np.ceil((1 - a) * samples.shape[0])); srt = np.sort(samples, axis=0)
            variants[f"cvar_plus_{a}"], variants[f"cvar_minus_{a}"] = srt[-k:].mean(0), srt[:k].mean(0)
    c2 = []
    for name, v in variants.items():
        nd = ndcg_at(cand, v, qrels)
        c2.append({"variant": name, "delta": float((nd - nd_det).mean()), "p": float(ttest_rel(nd, nd_det).pvalue)})
    c2 = pd.DataFrame(c2); c2["holm_p"] = P1.holm(c2["p"].to_numpy())
    res.update({"c2_n_variants": len(c2), "c2_max_delta": float(c2["delta"].max()), "c2_min_delta": float(c2["delta"].min()),
                "c2_gains_p05": int(((c2["p"] < 0.05) & (c2["delta"] > 0)).sum()),
                "c2_gains_holm05": int(((c2["holm_p"] < 0.05) & (c2["delta"] > 0)).sum())})
    c = cand.reset_index(drop=True)
    for judged_only in (False, True):
        tag = "judged" if judged_only else "top200"
        I, J, y, q, _ = P1.build_pairs(c, judged_only)
        d = s[I] - s[J]; z = (mu[I] - mu[J]) / np.maximum(np.sqrt(sd[I] ** 2 + sd[J] ** 2), np.finfo(float).eps)
        res[f"erce_det_{tag}"] = P1.erce(P1.p_det(d), y)[0]; res[f"erce_mc_{tag}"] = P1.erce(P1.p_mc(z), y)[0]
        for k_, v_ in P1.temperature_erce(d, z, y, q).items():
            res[f"{k_}_{tag}"] = v_
        au = P2.per_query_auroc(c, judged_only)
        dq = (au["auroc_ratio"] - au["auroc_margin"]).to_numpy()
        res.update({f"auroc_margin_{tag}": float(au["auroc_margin"].mean()), f"auroc_ratio_{tag}": float(au["auroc_ratio"].mean()),
                    f"auroc_sigma_only_{tag}": float(au["auroc_sigma_only"].mean()),
                    f"auroc_ratio_minus_margin_p_{tag}": float(ttest_rel(au["auroc_ratio"], au["auroc_margin"]).pvalue),
                    f"auroc_ratio_better_{tag}": f"{int((dq > 0).sum())}/{len(dq)}"})
    res["r2_sigma_given_mu"] = P2.redundancy(c)
    if samples is not None:
        res["r2_skew_given_mu"] = r2_given_mu(c, skew(samples, axis=0))
        res["r2_entropy_given_mu"] = r2_given_mu(c, differential_entropy(samples, axis=0))
        k = int(np.ceil(0.10 * samples.shape[0])); srt = np.sort(samples, axis=0)
        res["r2_cvar_plus_0.90_given_mu"] = r2_given_mu(c, srt[-k:].mean(0))
        res["r2_cvar_minus_0.90_given_mu"] = r2_given_mu(c, srt[:k].mean(0))
    return res, c2


def load_qrels(path):
    q = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); out = {}
    for a, b, r in q.itertuples(index=False):
        out.setdefault(a, {})[b] = int(r)
    return out


def selftest():
    # the published reference: the untouched artifact when run from the repository, or the copy that the
    # replication keeps under _published/ when run from the working directory
    options = [HERE.parent.parent / "bc-rag-cohen-repro-pakdd2027" / "results" / "ecir" / "trecdl19" / "cohen-bert-l2-B-vs-D",
               REPO / "results" / "ecir" / "trecdl19" / "_published" / "cohen-bert-l2-B-vs-D"]
    d = next(o for o in options if (o / "trecdl19_crossenc_candidates.csv").exists())
    cand = pd.read_csv(d / "trecdl19_crossenc_candidates.csv", dtype={"query_id": str, "doc_name": str})
    res, c2 = analyse(cand, load_qrels(d / "trecdl19_qrels.csv"))
    pub = pd.read_csv(d / "ndcg_trecdl19.csv").set_index("ranking")
    lit = pd.read_csv(d / "erce_trecdl19.csv").set_index("variant")["erce"]
    checks = [("nDCG@200 det", res["ndcg200_det"], pub.loc["ce_deterministic", "ndcg@200"]),
              ("nDCG@200 mu", res["ndcg200_mu"], pub.loc["ce_mu", "ndcg@200"]),
              ("C1 p", res["c1_p_mu_vs_det"], pub.loc["ce_mu", "ttest_p@200_vs_ce_deterministic"]),
              ("gauss_plus_0.9 delta", float(c2.set_index("variant").loc["gauss_plus_0.9", "delta"]),
               pub.loc["gauss_plus_0.90", "d_ndcg@200_vs_ce_deterministic"]),
              ("ERCE det", res["erce_det_top200"], lit["deterministic"]), ("ERCE mc", res["erce_mc_top200"], lit["mc"])]
    ok = True
    for name, mine, ref in checks:
        good = abs(mine - ref) < 1e-9; ok &= good
        print(f"  {name:22s} mine {mine:.10f} published {ref:.10f} {'OK' if good else 'DIFFERENT'}")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    if A.selftest:
        sys.exit(0 if selftest() else 1)
    assert selftest(), "analysis does not reproduce the published numbers"
    EXTRA.mkdir(exist_ok=True)
    sys.argv = [sys.argv[0], "--repo", str(REPO)]
    sys.path.insert(0, str(REPO))
    import run_n16_cohen_head as R
    torch = R.torch

    def pool(year):
        if year == 19:
            cand, pairs = R.trec_pool()
            return cand, pairs, load_qrels(R.OUT / "trecdl19_qrels.csv")
        P = REPO / "results" / "ecir" / "trecdl20" / "bm25_pool"
        queries = json.load(open(P / "dl20_queries.json")); qrels = load_qrels(P / "dl20_qrels.csv"); rows, txt = [], {}
        for line in open(P / "dl20_pool_top200.jsonl"):
            r = json.loads(line); q, d = str(r["query_id"]), str(r["pid"]); txt[d] = r["text"]; rel = qrels[q].get(d)
            rows.append({"query_id": q, "cand_rank_bm25": r["rank"] - 1, "doc_name": d, "bm25_score": r["score"],
                         "judged": int(rel is not None), "rel": int(rel or 0), "correct": int((rel or 0) >= 2)})
        cand = pd.DataFrame(rows); assert cand["query_id"].nunique() == 54 and len(cand) == 54 * 200
        return cand, [(queries[q], txt[d]) for q, d in zip(cand["query_id"], cand["doc_name"])], qrels

    @torch.no_grad()
    def full_network(model, pairs, T, seed=11, bs=512):
        """T stochastic passes with dropout active in every layer (encoder and head)."""
        model.train(); torch.manual_seed(seed); out = []
        for i in range(0, len(pairs), bs):
            b = {k: v.to(R.DEV) for k, v in R.tok_pairs([x[0] for x in pairs[i:i + bs]], [x[1] for x in pairs[i:i + bs]]).items()}
            out.append(torch.stack([model.head(model.encode(b), sample=True)[0] for _ in range(T)]).float().cpu())
        model.eval()
        return torch.cat(out, 1).numpy()

    rows = []
    seeds = [int(s) for s in A.seeds.split(",")]
    out_csv = EXTRA / ("extras_summary.csv" if seeds == [1] else f"extras_summary_seeds-{'-'.join(map(str, seeds))}.csv")
    for key, seed in [(k, s) for k in A.keys.split(",") for s in seeds]:
        suf = "" if seed == 1 else f"-s{seed}"
        mD, _ = R.train(key, "D", seed, None); mB, _ = R.train(key, "B", seed, None)   # resumed from the checkpoints
        for year in (19, 20):
            cand, pairs, qrels = pool(year)
            detD, _ = R.score(mD, pairs); detB, headB = R.score(mB, pairs, T=A.T, seed=11)
            runs = {"B head-only (Cohen), det = D": (detD, headB), "B head-only (Cohen), det = B": (detB, headB),
                    "B full-network dropout, det = B": (detB, full_network(mB, pairs, A.T)),
                    "D full-network dropout, det = D": (detD, full_network(mD, pairs, A.T))}
            for name, (det, S) in runs.items():
                c = cand.copy(); c["ce_deterministic"] = det; c["ce_mu"] = S.mean(0); c["ce_sigma"] = S.std(0, ddof=1)
                tag = f"bert-{key}{suf}_dl{year}_" + name.split(",")[0].replace(" ", "_").replace("(", "").replace(")", "") + ("_detD" if "det = D" in name else "_detB")
                c.to_csv(EXTRA / f"{tag}_candidates.csv", index=False); np.save(EXTRA / f"{tag}_samples.npy", S.astype("float32"))
                res, c2 = analyse(c, qrels, S); c2.to_csv(EXTRA / f"{tag}_c2.csv", index=False)
                rows.append({"model": f"bert-{key}-s{seed}", "collection": f"TREC DL 20{year}", "run": name, **res})
                R.log("EXTRA", tag, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
                pd.DataFrame(rows).to_csv(out_csv, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(pd.DataFrame(rows).set_index(["model", "collection", "run"]).T.round(4).to_string())


if __name__ == "__main__":
    main()
