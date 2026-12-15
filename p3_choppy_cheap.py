"""Choppy list-truncation control with cheap deterministic features.

The original analysis feeds Choppy either the deterministic score (one input) or four statistics of
the MC-Dropout score distribution (four inputs), and attributes the gain to the shape of the
distribution. This script trains Choppy on four-input variants that need no sampling, with the same
model, folds and seeds, to test whether the gain requires uncertainty at all.

The analysis plan is fixed in p3_PREESPECIFICACION.md. The Choppy model and its training loop are
imported unchanged from the original artifact.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "bc-rag-cohen-repro-pakdd2027"
TREC = REPO / "results" / "ecir" / "trecdl19"
OUT = HERE / "out"
SETUPS = {"L2-s1": "cohen-bert-l2-B-vs-D", "L2-s2": "cohen-bert-l2-B-vs-D-s2", "L2-s3": "cohen-bert-l2-B-vs-D-s3",
          "L2-s4": "cohen-bert-l2-B-vs-D-s4", "L2-s5": "cohen-bert-l2-B-vs-D-s5"}
N, REL, WINDOW = 200, 2, 5

spec = importlib.util.spec_from_file_location("choppy_orig", REPO / "experiments" / "choppy_cutoff_n18.py")
CH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CH)


def build(setup_dir):
    """Per-query feature tensors for every variant, lists ordered by the deterministic score."""
    cand = pd.read_csv(TREC / setup_dir / "trecdl19_crossenc_candidates.csv",
                       dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    qr = pd.read_csv(TREC / "trecdl19_qrels.csv", dtype={"query_id": str, "doc_name": str})
    Rq = qr[qr["rel"] >= REL].groupby("query_id").size()
    noise = np.random.RandomState(12345).normal(size=(len(cand), 3))
    qids = sorted(cand["query_id"].unique(), key=int)
    X = {v: [] for v in ("D", "CHEAP", "DSHAPE", "NOISE")}; C, keep = [], []
    for q in qids:
        idx = np.flatnonzero(cand["query_id"].to_numpy() == q)
        assert len(idx) == N
        det = cand["ce_deterministic"].to_numpy(float)[idx]
        rank = cand["cand_rank_bm25"].to_numpy(float)[idx]
        o = np.lexsort((rank, -det))
        s, r, b = det[o], rank[o], cand["bm25_score"].to_numpy(float)[idx][o]
        gap = np.append(s[:-1] - s[1:], 0.0)
        local = np.array([s[max(0, i - WINDOW): i + WINDOW + 1].std() for i in range(N)])
        X["D"].append(s[:, None])
        X["CHEAP"].append(np.column_stack([s, b, r, gap]))
        X["DSHAPE"].append(np.column_stack([s, gap, s[0] - s, local]))
        X["NOISE"].append(np.column_stack([s, noise[idx][o]]))
        R = int(Rq.get(q, 0))
        rels = (cand["rel"].to_numpy()[idx][o] >= REL).astype(float)
        C.append(CH.f1_curve(rels, R) if R > 0 else np.zeros(N))
        keep.append(R > 0 and C[-1].max() > 0)
    keep = np.array(keep)
    return np.array(qids)[keep], {v: np.stack(X[v])[keep] for v in X}, np.stack(C)[keep]


def pooled(fa, oa, fb, ob):
    """Difference in percent of oracle between two variants, with the paper's bootstrap and paired t test."""
    nq = len(fa)
    ratio = lambda i: 100 * (fa[i].mean() / oa[i].mean() - fb[i].mean() / ob[i].mean())
    bidx = np.random.default_rng(42).integers(0, nq, (2000, nq))
    bs = np.array([ratio(i) for i in bidx])
    return {"dpct": ratio(np.arange(nq)), "ci_low": float(np.percentile(bs, 2.5)),
            "ci_high": float(np.percentile(bs, 97.5)), "ttest_p": float(ttest_rel(fa, fb).pvalue),
            "queries_a_gt_b": int((fa > fb).sum()), "n_queries": nq}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="*", default=list(SETUPS))
    ap.add_argument("--variants", nargs="*", default=["D", "CHEAP", "DSHAPE", "NOISE"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    CH.DEVICE = a.device
    OUT.mkdir(exist_ok=True)
    pub = pd.read_csv(TREC / "n18_choppy_rel2_e300_perquery.csv", dtype={"query_id": str})

    print("== GATE 1: my pooling reproduces the published B - D ==")
    g = pub[pub.setup.isin(SETUPS)].groupby("query_id")[["F1_D", "F1_B", "oracle_D", "oracle_B"]].mean()
    g = g.loc[sorted(g.index, key=int)]          # numeric query order, as in the published pooling
    r = pooled(g.F1_B.to_numpy(), g.oracle_B.to_numpy(), g.F1_D.to_numpy(), g.oracle_D.to_numpy())
    print(f"  mine {r['dpct']:+.4f} [{r['ci_low']:+.4f}; {r['ci_high']:+.4f}] p={r['ttest_p']:.4f} | published +3.3289 [+0.7885; +5.8825] p=0.0150")
    if not (abs(r["dpct"] - 3.3289) < 1e-3 and abs(r["ci_low"] - 0.7885) < 1e-3 and abs(r["ttest_p"] - 0.0150) < 1e-3):
        sys.exit("GATE 1 FAILED")

    t0, rows = time.time(), []
    partial = OUT / f"p3_choppy_{a.tag}_perquery.csv"
    if a.resume and partial.exists():                 # keep the setups that finished before an interruption
        done = pd.read_csv(partial, dtype={"query_id": str})
        assert all(f"F1_{v}" in done.columns for v in a.variants), "previous run used other variants"
        rows = done.to_dict("records")
        print("resumed, setups already complete:", sorted(done.setup.unique()), flush=True)
    for st in a.setups:
        if any(r["setup"] == st for r in rows):
            continue
        qids, X, C = build(SETUPS[st])
        assert list(qids) == list(pub[pub.setup == st].query_id), "query set differs from the published run"
        nq = len(qids); f1 = {v: np.zeros((a.reps, nq)) for v in a.variants}
        for rep in range(a.reps):
            fold = np.random.RandomState(rep).permutation(nq) % 5
            for k in range(5):
                tr, te = fold != k, fold == k
                for v in a.variants:
                    cut, _ = CH.train_predict(X[v][tr], C[tr], X[v][te], seed=1000 * rep + k, epochs=a.epochs)
                    f1[v][rep, te] = C[te][np.arange(te.sum()), cut]
            print(f"{st} rep {rep + 1}/{a.reps} ({time.time() - t0:.0f} s)", flush=True)
        for i, q in enumerate(qids):
            rows.append({"setup": st, "query_id": q, "oracle": C[i].max(), **{f"F1_{v}": f1[v][:, i].mean() for v in a.variants}})
        pd.DataFrame(rows).to_csv(OUT / f"p3_choppy_{a.tag}_perquery.csv", index=False)

    mine = pd.DataFrame(rows)
    m = mine.merge(pub[["setup", "query_id", "F1_D", "F1_B", "oracle_D", "oracle_B"]], on=["setup", "query_id"],
                   suffixes=("", "_pub"))
    assert np.allclose(m["oracle"], m["oracle_D"], atol=1e-12), "oracle differs from the published run"
    g = m.groupby("query_id").mean(numeric_only=True)
    g = g.loc[sorted(g.index, key=int)]          # numeric query order, as in the published pooling
    pct = lambda f, o: 100 * g[f].mean() / g[o].mean()
    print(f"\n== percent of oracle, {len(a.setups)} seed(s) pooled, {len(g)} queries, {time.time() - t0:.0f} s ==")
    print(f"  published D {pct('F1_D_pub', 'oracle_D'):.2f} | published B {pct('F1_B', 'oracle_B'):.2f}")
    for v in a.variants:
        print(f"  mine {v:7s} {pct('F1_' + v, 'oracle'):.2f}")
    gate2 = abs(pct("F1_D", "oracle") - pct("F1_D_pub", "oracle_D"))
    print(f"\n== GATE 2: |my D - published D| = {gate2:.2f} points (limit 1.5) -> {'OK' if gate2 < 1.5 else 'FAILED'} ==")
    res = {"gate2_abs_diff": gate2}
    contrasts = [(v, "D", "oracle", "oracle") for v in a.variants if v != "D"]
    contrasts += [("B", v, "oracle_B", "oracle") for v in a.variants]
    print("\n== contrasts (a - b, percent of oracle [95% bootstrap CI], paired t) ==")
    for x, y, ox, oy in contrasts:
        fa = g["F1_B" if x == "B" else "F1_" + x].to_numpy(); fb = g["F1_" + y].to_numpy()
        r = pooled(fa, g[ox].to_numpy(), fb, g[oy].to_numpy())
        res[f"{x}_minus_{y}"] = r
        print(f"  {x + (' (published)' if x == 'B' else ''):14s} - {y:7s} {r['dpct']:+.2f} [{r['ci_low']:+.2f}; {r['ci_high']:+.2f}] "
              f"p={r['ttest_p']:.3f}  a>b in {r['queries_a_gt_b']}/{r['n_queries']}")
    json.dump(res, open(OUT / f"p3_choppy_{a.tag}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
