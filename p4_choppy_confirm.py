"""Confirmation of the list-truncation control on unseen data, with the replicated models.

Trains Choppy on the candidates and Monte Carlo samples written by ``local/extras_after_replica.py``
for TREC DL 2020 and TREC DL 2019, with five input variants (deterministic score, deterministic
shape features, cheap first-stage features, noise control, and the MC-Dropout distribution), using
the same folds and initialisation seeds for all of them. The analysis plan is in
p4_PREESPECIFICACION.md. The Choppy model and training loop are imported unchanged from the artifact.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import differential_entropy, skew

import p3_choppy_cheap as P3

CH, HERE = P3.CH, Path(__file__).resolve().parent
OUT = HERE / "out"
N, REL, WINDOW = 200, 2, 5
VARIANTS = ["D", "DSHAPE", "CHEAP", "NOISE", "B"]


def build(cand, samples, qrels_path):
    """Feature tensors per query. D-type variants are ordered by the deterministic score, B by the MC mean."""
    qr = pd.read_csv(qrels_path, dtype={"query_id": str, "doc_name": str})
    Rq = qr[qr["rel"] >= REL].groupby("query_id").size()
    noise = np.random.RandomState(12345).normal(size=(len(cand), 3))
    stats = np.column_stack([cand["ce_mu"], samples.var(0, ddof=1), skew(samples, axis=0), differential_entropy(samples, axis=0)])
    X = {v: [] for v in VARIANTS}; C = {"det": [], "mu": []}; keep, qids = [], sorted(cand["query_id"].unique(), key=int)
    for q in qids:
        idx = np.flatnonzero(cand["query_id"].to_numpy() == q); assert len(idx) == N
        det, mu = cand["ce_deterministic"].to_numpy(float)[idx], cand["ce_mu"].to_numpy(float)[idx]
        rank, rel = cand["cand_rank_bm25"].to_numpy(float)[idx], cand["rel"].to_numpy()[idx]
        R = int(Rq.get(q, 0))
        o = np.lexsort((rank, -det)); s, r, b = det[o], rank[o], cand["bm25_score"].to_numpy(float)[idx][o]
        gap = np.append(s[:-1] - s[1:], 0.0)
        local = np.array([s[max(0, i - WINDOW): i + WINDOW + 1].std() for i in range(N)])
        X["D"].append(s[:, None]); X["DSHAPE"].append(np.column_stack([s, gap, s[0] - s, local]))
        X["CHEAP"].append(np.column_stack([s, b, r, gap])); X["NOISE"].append(np.column_stack([s, noise[idx][o]]))
        C["det"].append(CH.f1_curve((rel[o] >= REL).astype(float), R) if R > 0 else np.zeros(N))
        om = np.lexsort((rank, -mu))
        X["B"].append(stats[idx][om]); C["mu"].append(CH.f1_curve((rel[om] >= REL).astype(float), R) if R > 0 else np.zeros(N))
        keep.append(R > 0 and C["det"][-1].max() > 0 and C["mu"][-1].max() > 0)
    keep = np.array(keep)
    return np.array(qids)[keep], {v: np.stack(X[v])[keep] for v in VARIANTS}, {k: np.stack(v)[keep] for k, v in C.items()}


def run(name, cand_path, samples_path, qrels_path, reps, epochs, tag):
    cand = pd.read_csv(cand_path, dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    samples = np.load(samples_path).astype(np.float64); assert samples.shape[1] == len(cand)
    qids, X, C = build(cand, samples, qrels_path); nq = len(qids)
    curve = {v: C["mu"] if v == "B" else C["det"] for v in VARIANTS}
    f1 = {v: np.zeros((reps, nq)) for v in VARIANTS}; t0 = time.time()
    for rep in range(reps):
        fold = np.random.RandomState(rep).permutation(nq) % 5
        for k in range(5):
            tr, te = fold != k, fold == k
            for v in VARIANTS:
                cut, _ = CH.train_predict(X[v][tr], curve[v][tr], X[v][te], seed=1000 * rep + k, epochs=epochs)
                f1[v][rep, te] = curve[v][te][np.arange(te.sum()), cut]
        print(f"{name} rep {rep + 1}/{reps} ({time.time() - t0:.0f} s)", flush=True)
    rows = pd.DataFrame({"collection": name, "query_id": qids, **{f"F1_{v}": f1[v].mean(0) for v in VARIANTS},
                         "oracle_det": C["det"].max(1), "oracle_mu": C["mu"].max(1)})
    rows.to_csv(OUT / f"p4_choppy_{tag}_{name}_perquery.csv", index=False)
    return rows


def report(rows, label):
    orc = lambda v: rows["oracle_mu" if v == "B" else "oracle_det"].to_numpy()
    print(f"\n== {label}: {len(rows)} queries, percent of oracle ==")
    print("  " + " | ".join(f"{v} {100 * rows['F1_' + v].mean() / orc(v).mean():.2f}" for v in VARIANTS))
    res = {}
    for a, b in [("DSHAPE", "D"), ("B", "DSHAPE"), ("B", "D"), ("NOISE", "D"), ("CHEAP", "D"), ("B", "CHEAP")]:
        r = P3.pooled(rows["F1_" + a].to_numpy(), orc(a), rows["F1_" + b].to_numpy(), orc(b)); res[f"{a}_minus_{b}"] = r
        print(f"  {a:7s} - {b:7s} {r['dpct']:+.2f} [{r['ci_low']:+.2f}; {r['ci_high']:+.2f}] p={r['ttest_p']:.3f}  a>b in {r['queries_a_gt_b']}/{r['n_queries']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extras", default=str(Path.home() / "replica_cohen" / "extras"))
    ap.add_argument("--app", default=str(Path.home() / "replica_cohen" / "bc-rag-app"))
    ap.add_argument("--key", default="l2"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=300); ap.add_argument("--device", default="cuda"); ap.add_argument("--tag", default="full")
    ap.add_argument("--only", default="", help="test hook: path prefix of a single candidates/samples pair, with a DL19 qrels file")
    a = ap.parse_args(); CH.DEVICE = a.device; OUT.mkdir(exist_ok=True); E, T = Path(a.extras), Path(a.app) / "results" / "ecir"
    if a.only:
        d = Path(a.only)
        sets = {"test": (d / "trecdl19_crossenc_candidates.csv", d / "trecdl19_crossenc_samples_T150.npy", d / "trecdl19_qrels.csv")}
    else:
        suf = "" if a.seed == 1 else f"-s{a.seed}"
        stem = lambda y: E / f"bert-{a.key}{suf}_dl{y}_B_head-only_Cohen_detD"
        sets = {"dl20": (f"{stem(20)}_candidates.csv", f"{stem(20)}_samples.npy", T / "trecdl20" / "bm25_pool" / "dl20_qrels.csv"),
                "dl19": (f"{stem(19)}_candidates.csv", f"{stem(19)}_samples.npy", T / "trecdl19" / "trecdl19_qrels.csv")}
    allrows, res = [], {}
    for name, (c, s, q) in sets.items():
        rows = run(name, c, s, q, a.reps, a.epochs, a.tag); allrows.append(rows); res[name] = report(rows, name)
    if len(allrows) > 1:
        res["pooled"] = report(pd.concat(allrows, ignore_index=True), "both collections pooled (secondary)")
    json.dump(res, open(OUT / f"p4_choppy_{a.tag}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
