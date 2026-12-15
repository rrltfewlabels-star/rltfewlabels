"""Out-of-domain evaluation of the replicated re-rankers (exploratory).

The BERT-L2 models trained on MS MARCO (deterministic model D and MC-Dropout model B, one pair per
seed) score the BM25 pools written by ``colab/beir_pools.py`` for collections of other domains.
Nothing is trained on these collections.  These collections judge few passages per query, so
passages without a judgment count as non-relevant (the usual convention for them) and ``judged`` is
set to 1 for every candidate; the real flag is kept in ``judged_in_qrels``.  For every collection and seed the script runs the same
analysis as for TREC DL (``local/extras_after_replica.analyse``: nDCG@200, CVaR re-ranking, ERCE
with and without temperature, redundancy of the uncertainty given the score, detection of mis-ordered
pairs) and the same list-truncation comparison (``p4_choppy_confirm``: deterministic score, score
shape, cheap first-stage features, noise control, MC-Dropout distribution).

Outputs in ``--out``: ``<collection>_s<seed>_candidates.csv``, ``ood_summary.csv`` (one row per
collection and seed), ``p4_choppy_ood_s<seed>_<collection>_perquery.csv`` and
``ood_truncation.json``.  Finished pieces are skipped on a re-run.

Usage: REPO_DIR=<working directory> python p14_out_of_domain.py --pools <dir> --ckpt <dir> --out <dir>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--pools", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--scratch", default="/content/ood_scratch", help="local directory for the Monte Carlo samples")
ap.add_argument("--seeds", default="1,2,3,4,5"); ap.add_argument("--key", default="l2")
ap.add_argument("--datasets", default="trec-covid,scifact,nfcorpus,fiqa,dbpedia-entity")
ap.add_argument("--T", type=int, default=150); ap.add_argument("--reps", type=int, default=10); ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--no-truncation", action="store_true")
ap.add_argument("--no-analysis", action="store_true", help="only write the scored candidates")
A = ap.parse_args()
REPO = Path(os.environ.get("REPO_DIR", "/content/bc-rag-app"))
OUT, SCR, POOLS = Path(A.out), Path(A.scratch), Path(A.pools)
OUT.mkdir(parents=True, exist_ok=True); SCR.mkdir(parents=True, exist_ok=True)

argv = sys.argv
sys.argv = [argv[0]]                                   # the imported modules parse the command line themselves
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "local"))
import extras_after_replica as E  # noqa: E402
import p4_choppy_confirm as P4  # noqa: E402
sys.argv = [argv[0], "--repo", str(REPO)]
sys.path.insert(0, str(REPO))
import run_n16_cohen_head as R  # noqa: E402
sys.argv = argv
torch = R.torch
P4.OUT = OUT
P4.CH.DEVICE = R.DEV


def load_pool(name):
    """Candidates, (query, passage) pairs and judgments of one collection."""
    P = POOLS / name
    queries = json.load(open(P / "queries.json")); qrels = E.load_qrels(P / "qrels.csv"); rows, pairs = [], []
    for line in open(P / "pool_top200.jsonl"):
        r = json.loads(line); q, d = str(r["query_id"]), str(r["pid"]); rel = qrels[q].get(d)
        rows.append({"query_id": q, "cand_rank_bm25": r["rank"] - 1, "doc_name": d, "bm25_score": r["score"],
                     "judged": 1, "judged_in_qrels": int(rel is not None), "rel": int(rel or 0), "correct": int((rel or 0) >= 2)})
        pairs.append((queries[q], r["text"]))
    return pd.DataFrame(rows), pairs, qrels


def load_model(kind, seed):
    m = R.build(A.key, kind, seed, R.STEPS * R.BATCH)
    m.load_state_dict(torch.load(Path(A.ckpt) / f"bert-{A.key}-{kind}-s{seed}.pt", map_location=R.DEV)); m.eval()
    return m


def main():
    summary_path, trunc_path = OUT / "ood_summary.csv", OUT / "ood_truncation.json"
    rows = pd.read_csv(summary_path).to_dict("records") if summary_path.exists() else []
    trunc = json.load(open(trunc_path)) if trunc_path.exists() else {}
    done = {(r["collection"], int(r["seed"])) for r in rows}
    pools = {}
    for seed in [int(s) for s in A.seeds.split(",")]:
        mD = mB = None
        for name in A.datasets.split(","):
            tag = f"{name}_s{seed}"; cpath, spath = OUT / f"{tag}_candidates.csv", SCR / f"{tag}_samples.npy"
            if name not in pools:
                pools[name] = load_pool(name)
            cand, pairs, qrels = pools[name]
            if not (cpath.exists() and spath.exists()):
                if mD is None:
                    mD, mB = load_model("D", seed), load_model("B", seed)
                t0 = time.time()
                with torch.no_grad():
                    det, _ = R.score(mD, pairs); _, S = R.score(mB, pairs, T=A.T, seed=11)
                c = cand.copy(); c["ce_deterministic"] = det; c["ce_mu"] = S.mean(0); c["ce_sigma"] = S.std(0, ddof=1)
                np.save(spath, S.astype("float32")); c.to_csv(cpath, index=False)
                print(f"scored {tag}: {len(c)} passages in {time.time() - t0:.0f} s", flush=True)
            if not A.no_analysis and (name, seed) not in done:
                c = pd.read_csv(cpath, dtype={"query_id": str, "doc_name": str}); S = np.load(spath)
                res, c2 = E.analyse(c, qrels, S); c2.to_csv(OUT / f"{tag}_c2.csv", index=False)
                rows.append({"collection": name, "seed": seed, **res}); pd.DataFrame(rows).to_csv(summary_path, index=False)
                print("ANALYSIS", tag, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
            if not A.no_truncation and tag not in trunc:
                pq = P4.run(name, cpath, spath, POOLS / name / "qrels.csv", A.reps, A.epochs, f"ood_s{seed}")
                trunc[tag] = P4.report(pq, tag); json.dump(trunc, open(trunc_path, "w"), indent=1)
    if A.no_analysis:
        return
    cols = ["collection", "seed", "n_queries", "ndcg200_det", "ndcg200_mu", "c2_gains_holm05", "erce_det_top200", "erce_mc_top200",
            "r2_sigma_given_mu", "auroc_margin_top200", "auroc_ratio_top200"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(rows)[cols].round(4).to_string(index=False))
    for tag, r in trunc.items():
        d = r["DSHAPE_minus_D"]; b = r["B_minus_D"]
        print(f"TRUNCATION {tag:22s} DSHAPE-D {d['dpct']:+.2f} p={d['ttest_p']:.3f} | B-D {b['dpct']:+.2f} p={b['ttest_p']:.3f}")


if __name__ == "__main__":
    main()
