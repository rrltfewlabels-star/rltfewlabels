"""Value of the per-query assignment of depth: the cuts of a rule against the same cuts shuffled among the queries
(implements p72_NOTA_2026-12-13.md; exploratory).

Uses the stored answers for every depth of a p49 configuration and the draws and fitting of p50.

Usage: python p72_shuffled_depths.py hotpotqa|nq minilm6|bgem3
"""
import json
import os
import sys

import numpy as np

os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; sys.argv = [sys.argv[0], "report", sys.argv[1], sys.argv[2]]
import p34_rag_answers as base  # noqa: E402
import p49_rag_variants as v  # noqa: E402

N, CAP, BOOT, DRAWS, NL = v.N, v.CAP, v.BOOT, 200, 10


def main():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); nq = len(P["queries"]); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S, Y = np.stack([G[q["qid"]][1] for q in P["queries"]]), np.stack([G[q["qid"]][2] for q in P["queries"]]); hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1)
    FB = {b: (1 + b * b) * hits / (k + b * b * R) for b in (1, 3)}; V = S - S[:, :1]; idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq)); rows = np.arange(nq)
    grid = np.quantile(np.unique(V[:, :CAP]), np.linspace(0, 1, 4000)); c8 = v.cut(V, grid[np.abs(np.array([v.cut(V, t).mean() for t in grid]) - 8).argmin()])
    print(f"{v.DATA}, re-ranker {v.RR}, {nq} queries; original cuts against the same cuts shuffled among the queries\nreader    rule                 passages | answer F1: original shuffled | difference [95 % interval] | prompt tokens: original shuffled")
    for tag in ("qwen7b", "phi35", "qwen14b"):
        if not (v.W / f"answers_{tag}.jsonl").exists():
            continue
        A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.W / f"answers_{tag}.jsonl"))}
        AF = np.array([[max(base.answer_f1(A[(q["qid"], m)]["answer"], x) for x in q["gold"]) for m in range(CAP + 1)] for q in P["queries"]]); TK = np.array([[A[(q["qid"], m)]["tokens"] for m in range(CAP + 1)] for q in P["queries"]], float)
        res = {}
        for b in FB:
            o, s, to, ts, kk, cnt = (np.zeros(nq) for _ in range(6))
            for d in range(DRAWS):
                perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; c = v.cut(V, base.fit(V[tr], FB[b][tr]))[te]; sh = c[np.random.RandomState(1000 + d).permutation(len(te))]
                o[te] += AF[te, c]; s[te] += AF[te, sh]; to[te] += TK[te, c]; ts[te] += TK[te, sh]; kk[te] += c; cnt[te] += 1
            res[f"margin (F{b}), 10 labels"] = (o / cnt, s / cnt, to / cnt, ts / cnt, kk / cnt)
        s, ts = np.zeros(nq), np.zeros(nq)
        for i in range(DRAWS):
            sh = c8[np.random.RandomState(1000 + i).permutation(nq)]; s += AF[rows, sh]; ts += TK[rows, sh]
        res["margin, 8 on average"] = (AF[rows, c8], s / DRAWS, TK[rows, c8], ts / DRAWS, c8.astype(float))
        for name, (o, s, to, ts, kk) in res.items():
            d = o - s; boot = d[idx].mean(1); print(f"{tag:9s} {name:22s} {kk.mean():6.2f} | {o.mean():.4f} {s.mean():.4f} | {d.mean():+.4f} [{np.percentile(boot, 2.5):+.4f}; {np.percentile(boot, 97.5):+.4f}] | {to.mean():6.0f} {ts.mean():6.0f}")


if __name__ == "__main__":
    main()
