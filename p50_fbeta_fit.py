"""Rules fitted on a recall-weighted passage measure, judged by the answer (implements p50_PREESPECIFICACION.md).

Uses the files of a p49 configuration (plan, candidate scores, answers for every number of passages).
Fixed depth, margin and range are fitted with ten labelled queries on F-beta of the passages,
beta = 1, 2, 3, 5, and scored by the F1 of the answer of the reader.  A second, label-free part
compares score thresholds and fixed depths at the same mean number of passages.

Usage: READER=... python p50_fbeta_fit.py hotpotqa|nq minilm6|bgem3
"""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0], "report"] + sys.argv[1:3]
import p49_rag_variants as v  # noqa: E402

base, N, CAP, BOOT, DRAWS, NL, BETAS, BUDGETS = v.base, v.N, v.CAP, v.BOOT, 200, 10, (1, 2, 3, 5), (1, 2, 3, 4, 5, 6, 8, 10, 15, 20)


def main():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.ANSWERS))}; nq = len(P["queries"]); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S, Y = [], []
    for q in P["queries"]:
        docs, det, y = G[q["qid"]]; assert list(docs[:CAP]) == q["docs"]; S.append(det); Y.append(y)
    S, Y = np.stack(S), np.stack(Y); hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1); FB = {b: (1 + b * b) * hits / (k + b * b * R) for b in BETAS}
    AF, TK = np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1))
    for j, q in enumerate(P["queries"]):
        for m in range(CAP + 1):
            a = A[(q["qid"], m)]; AF[j, m] = max(base.answer_f1(a["answer"], x) for x in q["gold"]); TK[j, m] = a["tokens"]
    V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}; rows = np.arange(nq); idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq))
    names = [f"{r} (F{b})" for b in BETAS for r in ("fixed", "margin", "range")]; M = {m: {r: np.zeros(nq) for r in names} for m in ("f1", "k", "tokens")}; cnt = np.zeros(nq)
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1
        for b in BETAS:
            cuts = {f"fixed (F{b})": np.full(nq, min(int(FB[b][tr].mean(0).argmax()) + 1, CAP))}
            for r in V:
                cuts[f"{r} (F{b})"] = v.cut(V[r], base.fit(V[r][tr], FB[b][tr]))
            for r, c in cuts.items():
                M["f1"][r][te] += AF[te, c[te]]; M["k"][r][te] += c[te]; M["tokens"][r][te] += TK[te, c[te]]
    for m in M:
        for r in M[m]:
            M[m][r] /= cnt
    for m in (5, 10, 20):
        M["f1"][f"k={m}"], M["k"][f"k={m}"], M["tokens"][f"k={m}"] = AF[:, m], np.full(nq, float(m)), TK[:, m]

    def test(x, y):
        d = x - y; boot = d[idx].mean(1); return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
    print(f"{v.DATA}, {nq} queries, reader {v.READER}, re-ranker {v.RR}, {NL} labelled queries, {DRAWS} draws, cuts capped at {CAP}\n{'rule (fitted on)':16s} {'answer F1':>10s} {'passages':>9s} {'tokens':>8s}")
    for r in sorted(M["f1"], key=lambda r: M["k"][r].mean()):
        print(f"{r:16s} {M['f1'][r].mean():10.4f} {M['k'][r].mean():9.2f} {M['tokens'][r].mean():8.0f}")
    primary = [("margin (F3)", "margin (F1)"), ("margin (F3)", "k=10"), ("margin (F3)", "fixed (F3)")]; ps = [test(M["f1"][a], M["f1"][b]) for a, b in primary]; order = np.argsort([p[3] for p in ps]); adj = [0.0] * 3; top = 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (3 - rank) * ps[i][3])); adj[i] = top
    print("primary tests, mean difference in answer F1 [95 % bootstrap interval], p, Holm-adjusted p over the three")
    for (a, b), (o, lo, hi, p), h in zip(primary, ps, adj):
        print(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}, Holm p={h:.4f}")
    print("secondary")
    for a, b in [("range (F3)", "range (F1)"), ("range (F3)", "k=10"), ("range (F3)", "fixed (F3)")] + [(f"{r} (F{b})", "k=10") for b in (2, 5) for r in ("margin", "range")] + [("fixed (F3)", "k=10"), ("fixed (F5)", "k=10")]:
        o, lo, hi, p = test(M["f1"][a], M["f1"][b]); print(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}")
    print("\nquality against cost without labels: threshold delivering m passages on average against the fixed depth m")
    print(f"{'m':>3s} {'k=m':>8s} " + " ".join(f"{r + ' F1':>10s} {'passages':>9s} {'difference to k=m [95 % interval]':>36s}" for r in V))
    for m in BUDGETS:
        line = f"{m:3d} {AF[:, m].mean():8.4f} "
        for r in V:
            grid = np.quantile(np.unique(V[r][:, :CAP]), np.linspace(0, 1, 4000)); mean_k = np.array([v.cut(V[r], t).mean() for t in grid]); c = v.cut(V[r], grid[np.abs(mean_k - m).argmin()])
            o, lo, hi, p = test(AF[rows, c], AF[:, m]); line += f"{AF[rows, c].mean():10.4f} {c.mean():9.2f} {f'{o:+.4f} [{lo:+.4f}; {hi:+.4f}]':>36s} "
        print(line)


if __name__ == "__main__":
    main()
