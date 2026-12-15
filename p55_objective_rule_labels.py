"""Rule, fitting objective and number of labelled queries on a common set of cuts (implements p55_NOTA_2026-12-02.md).

Uses the files of a p49 configuration.  Fixed depth, margin and range are fitted on passage F1, passage
F3 or answer F1 with 10, 50, 200 or 500 labelled queries, always over cuts 1 to 30, on five partitions of
the queries into a fitting and an evaluation half.  Also prints the per-query controls and, with
--gate, the three numbers of the original protocol that have to match the output of p47.

Usage: READER=... python p55_objective_rule_labels.py hotpotqa|nq minilm6|bgem3 [--gate]
"""
import json
import sys

import numpy as np

GATE = "--gate" in sys.argv; sys.argv = [sys.argv[0], "report"] + [a for a in sys.argv[1:] if a != "--gate"][:2]
import p49_rag_variants as v  # noqa: E402

base, N, CAP, SIZES, PARTS = v.base, v.N, v.CAP, (10, 50, 200, 500), 5


def fit_threshold(D, G):
    """Smallest threshold on D (n x CAP, ascending) with the highest mean of G (n x CAP, value at cut k in column k - 1)."""
    cand = np.unique(D); k = np.maximum(np.stack([np.searchsorted(d, cand, side="right") for d in D]), 1); return cand[int(np.argmax(np.round(np.take_along_axis(G, k - 1, 1).mean(0), 12)))]


def cuts(D, t):
    return np.maximum((D <= t).sum(1), 1)


def main():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.ANSWERS))}; nq = len(P["queries"]); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S = np.stack([G[q["qid"]][1] for q in P["queries"]]); Y = np.stack([G[q["qid"]][2] for q in P["queries"]]); hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1)
    AF, EM, TK = np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1))
    for j, q in enumerate(P["queries"]):
        for m in range(CAP + 1):
            a = A[(q["qid"], m)]; AF[j, m] = max(base.answer_f1(a["answer"], x) for x in q["gold"]); EM[j, m] = any(base.norm(a["answer"]) == base.norm(x) for x in q["gold"]); TK[j, m] = a["tokens"]
    rows = np.arange(nq)
    if GATE:
        C = 2 * hits / (k + R); V = S - S[:, :1]; tot = {r: np.zeros(nq) for r in ("margin (passage)", "margin (answer)", "fixed (answer)")}; cnt = np.zeros(nq)
        for d in range(200):
            perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:10], perm[10:]; cnt[te] += 1; T = np.unique(V[tr][:, :CAP])[::-1]
            c = {"margin (passage)": v.cut(V, base.fit(V[tr], C[tr])), "margin (answer)": v.cut(V, T[np.array([AF[tr, v.cut(V[tr], t)].mean() for t in T]).argmax()]), "fixed (answer)": np.full(nq, int(AF[tr, 1:].mean(0).argmax()) + 1)}
            for r in tot:
                tot[r][te] += AF[te, c[r][te]]
        print("gate, original protocol: " + ", ".join(f"{r} {(tot[r] / cnt).mean():.4f}" for r in tot)); return
    OBJ = {"passage F1": (2 * hits / (k + R))[:, :CAP], "passage F3": (10 * hits / (k + 9 * R))[:, :CAP], "answer F1": AF[:, 1:]}
    D = {"margin": (S[:, :1] - S)[:, :CAP], "range": ((S[:, :1] - S) / (S[:, :1] - S[:, -1:] + 1e-8))[:, :CAP]}
    print(f"{v.DATA}, {nq} queries, reader {v.READER}, re-ranker {v.RR}; every rule fitted and evaluated on cuts 1 to {CAP}; {PARTS} partitions into 500 fitting and 500 evaluation queries")
    print("controls on all queries (cut chosen per query with its own labels; smallest cut among ties)\n" + f"{'control':28s} {'answer F1':>10s} {'exact':>7s} {'passages':>9s} {'tokens':>8s}   answer F1 over tied cuts: lowest, highest")
    for m in (5, 10):
        print(f"{'fixed depth ' + str(m):28s} {AF[:, m].mean():10.4f} {EM[:, m].mean():7.4f} {m:9.2f} {TK[:, m].mean():8.0f}")
    for name, g in OBJ.items():
        c = g.argmax(1) + 1; tie = np.isclose(g, g.max(1, keepdims=True)); lo = np.where(tie, AF[:, 1:], np.inf).min(1).mean(); hi = np.where(tie, AF[:, 1:], -np.inf).max(1).mean()
        print(f"{'best cut of ' + name:28s} {AF[rows, c].mean():10.4f} {EM[rows, c].mean():7.4f} {c.mean():9.2f} {TK[rows, c].mean():8.0f}" + (f"   {lo:.4f}, {hi:.4f}" if name != "answer F1" else ""))
    res = {}
    for p in range(PARTS):
        perm = np.random.RandomState(1000 + p).permutation(nq); pool, te = perm[:500], perm[500:]
        for n in SIZES:
            tr = pool[:n]
            for o, g in OBJ.items():
                c = {"fixed": np.full(nq, int(np.argmax(np.round(g[tr].mean(0), 12))) + 1)}
                for r in D:
                    c[r] = cuts(D[r], fit_threshold(D[r][tr], g[tr]))
                for r in c:
                    res.setdefault((r, o, n), []).append((AF[te, c[r][te]].mean(), EM[te, c[r][te]].mean(), c[r][te].mean(), TK[te, c[r][te]].mean()))
    ref = [np.mean([AF[np.random.RandomState(1000 + p).permutation(nq)[500:], m].mean() for p in range(PARTS)]) for m in (5, 10)]
    print(f"\nfitted rules, mean over the evaluation halves (fixed depth 5: {ref[0]:.4f}, fixed depth 10: {ref[1]:.4f} on the same halves)")
    print(f"{'rule':7s} {'fitted on':11s} {'n':>4s} {'answer F1':>10s} {'sd':>7s} {'exact':>7s} {'passages':>9s} {'tokens':>8s}")
    for o in OBJ:
        for r in ("fixed", "margin", "range"):
            for n in SIZES:
                a = np.array(res[(r, o, n)]); print(f"{r:7s} {o:11s} {n:4d} {a[:, 0].mean():10.4f} {a[:, 0].std():7.4f} {a[:, 1].mean():7.4f} {a[:, 2].mean():9.2f} {a[:, 3].mean():8.0f}")
    print("\ndifferences in answer F1 per partition (mean, lowest, highest over the five partitions)")
    def diff(a, b):
        d = np.array([x[0] - y[0] for x, y in zip(res[a], res[b])]); return f"{d.mean():+.4f} ({d.min():+.4f}, {d.max():+.4f})"
    for n in SIZES:
        print(f"  n={n:3d}: margin(answer) - fixed(answer) {diff(('margin', 'answer F1', n), ('fixed', 'answer F1', n))} | range(answer) - fixed(answer) {diff(('range', 'answer F1', n), ('fixed', 'answer F1', n))} | margin(answer) - margin(passage F1) {diff(('margin', 'answer F1', n), ('margin', 'passage F1', n))} | margin(passage F3) - fixed(passage F3) {diff(('margin', 'passage F3', n), ('fixed', 'passage F3', n))}")


if __name__ == "__main__":
    main()
