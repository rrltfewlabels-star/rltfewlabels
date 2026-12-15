"""A token-budget reference that ignores the scores, against fixed depth and score thresholds at comparable prompt tokens
(implements p61_NOTA_2026-12-02.md; retrospective and descriptive).

Uses the files of a p49 configuration; cuts 1 to 30; five partitions into a calibration and an evaluation half.

Usage: READER=... python p61_token_prefix.py hotpotqa|nq minilm6|bgem3
"""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0], "report"] + sys.argv[1:3]
import p49_rag_variants as v  # noqa: E402

base, CAP = v.base, v.CAP


def main():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.ANSWERS))}; nq = len(P["queries"]); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S = np.stack([G[q["qid"]][1] for q in P["queries"]]); AF, TK = np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1))
    for j, q in enumerate(P["queries"]):
        for m in range(CAP + 1):
            a = A[(q["qid"], m)]; AF[j, m] = max(base.answer_f1(a["answer"], x) for x in q["gold"]); TK[j, m] = a["tokens"]
    D = {"margin": (S[:, :1] - S)[:, :CAP], "range": ((S[:, :1] - S) / (S[:, :1] - S[:, -1:] + 1e-8))[:, :CAP], "prefix": TK[:, 1:]}
    print(f"{v.DATA}, {nq} queries, reader {v.READER}, re-ranker {v.RR}; thresholds and token budget calibrated on one half to the mean prompt tokens of a fixed depth m, applied to the other half; mean (lowest, highest) over five overlapping partitions")
    print(f"{'m':>3s} | tokens: {'fixed':>6s} {'prefix':>6s} {'margin':>6s} {'range':>6s} | {'margin - fixed':>26s} | {'prefix - fixed':>26s} | {'margin - prefix':>26s} | {'range - prefix':>26s}")
    for m in (2, 3, 5, 8, 10, 15):
        tok = {r: [] for r in ("fixed", "prefix", "margin", "range")}; f1 = {r: [] for r in tok}
        for p in range(5):
            perm = np.random.RandomState(1000 + p).permutation(nq); a, b = perm[:500], perm[500:]; target = TK[a, m].mean(); tok["fixed"].append(TK[b, m].mean()); f1["fixed"].append(AF[b, m].mean())
            for r in D:
                cand = np.unique(D[r][a]); kc = np.maximum(np.stack([np.searchsorted(d, cand, side="right") for d in D[r][a]]), 1); t = cand[int(np.abs(np.take_along_axis(TK[a, 1:], kc - 1, 1).mean(0) - target).argmin())]
                c = np.maximum((D[r][b] <= t).sum(1), 1); tok[r].append(TK[b, c].mean()); f1[r].append(AF[b, c].mean())
        d = lambda x, y: (lambda z: f"{z.mean():+.4f} ({z.min():+.4f}, {z.max():+.4f})")(np.array(f1[x]) - np.array(f1[y]))
        print(f"{m:3d} |         {np.mean(tok['fixed']):6.0f} {np.mean(tok['prefix']):6.0f} {np.mean(tok['margin']):6.0f} {np.mean(tok['range']):6.0f} | {d('margin', 'fixed'):>26s} | {d('prefix', 'fixed'):>26s} | {d('margin', 'prefix'):>26s} | {d('range', 'prefix'):>26s}")


if __name__ == "__main__":
    main()
