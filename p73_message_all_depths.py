"""The rules fitted on passage labels under another system message (implements p73_PREESPECIFICACION.md).

HotpotQA with bge-reranker-v2-m3, the 1 000 evaluation queries, every number of passages from 0 to 30, system
message B of p69.  The generation function of p49_rag_variants.py is called without modification, with the reader,
the answer file and the system message pointed to those of this experiment.

Stages:
  generate 7b|14b   resumable
  report            gates and the three comparisons, under both messages, with the paired contrasts

Usage: python p73_message_all_depths.py generate 7b|14b
       python p73_message_all_depths.py report [--original-only]
"""
import json
import os
import sys

import numpy as np

READERS = {"7b": "Qwen/Qwen2.5-7B-Instruct", "14b": "Qwen/Qwen2.5-14B-Instruct"}
MESSAGE_B = "You answer questions using the passages provided. Reply with the short answer only. Do not explain."
os.environ["READER"] = READERS["7b"]; STAGE, ARGS = sys.argv[1], sys.argv[2:]; sys.argv = [sys.argv[0], "report", "hotpotqa", "bgem3"]
import p34_rag_answers as base  # noqa: E402
import p49_rag_variants as v  # noqa: E402

N, CAP, BOOT, DRAWS, NL = v.N, v.CAP, v.BOOT, 200, 10


def yes_no(a):
    return a.strip().lower().rstrip(".") in ("yes", "no")


def generate(r):
    tag = f"qwen{r}_pb"; v.SHORT[READERS[r]] = tag; v.READER = READERS[r]; v.ANSWERS = v.W / f"answers_{tag}.jsonl"; base.SYSTEM = MESSAGE_B; v.generate()


def differences(tag):
    """Per-query values of the three comparisons, mean answer F1 and share of yes/no by depth, and the stored prompt tokens."""
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.W / f"answers_{tag}.jsonl"))}; nq = len(P["queries"]); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S, Y = np.stack([G[q["qid"]][1] for q in P["queries"]]), np.stack([G[q["qid"]][2] for q in P["queries"]]); hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1)
    FB = {b: (1 + b * b) * hits / (k + b * b * R) for b in (1, 3)}; V = S - S[:, :1]; rows = np.arange(nq)
    AF = np.array([[max(base.answer_f1(A[(q["qid"], m)]["answer"], x) for x in q["gold"]) for m in range(CAP + 1)] for q in P["queries"]]); YN = np.array([[yes_no(A[(q["qid"], m)]["answer"]) for m in range(CAP + 1)] for q in P["queries"]]); TK = np.array([[A[(q["qid"], m)]["tokens"] for m in range(CAP + 1)] for q in P["queries"]])
    M = {b: np.zeros(nq) for b in FB}; cnt = np.zeros(nq)
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1
        for b in FB:
            M[b][te] += AF[te, v.cut(V, base.fit(V[tr], FB[b][tr]))[te]]
    best = AF[rows, FB[1][:, :CAP].argmax(1) + 1]
    return {"margin (F1) - k=10": M[1] / cnt - AF[:, 10], "margin (F3) - margin (F1)": M[3] / cnt - M[1] / cnt, "best cut of passage F1 - k=10": best - AF[:, 10]}, AF.mean(0), YN.mean(0), TK, best.mean()


def report():
    idx = None
    for r in READERS:
        out = {}
        for tag in (f"qwen{r}", f"qwen{r}_pb"):
            if (v.W / f"answers_{tag}.jsonl").exists() and not (tag.endswith("_pb") and "--original-only" in ARGS):
                out[tag] = differences(tag)
        if f"qwen{r}" not in out:
            continue
        D0, f0, y0, t0, b0 = out[f"qwen{r}"]; nq = len(next(iter(D0.values()))); idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq)) if idx is None else idx

        def line(d):
            b = d[idx].mean(1); return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}; {np.percentile(b, 97.5):+.4f}]"
        print(f"hotpotqa, re-ranker bgem3, reader {READERS[r]}, {nq} queries\n  original message; mean answer F1 of the best cut of passage F1 {b0:.4f}, of a fixed depth of ten {f0[10]:.4f}")
        for name, d in D0.items():
            print(f"    {name}: {line(d)}")
        if f"qwen{r}_pb" in out:
            D1, f1, y1, t1, b1 = out[f"qwen{r}_pb"]; print(f"  gate: prompt tokens with message B minus those of the original message: {sorted(set((t1 - t0).ravel().tolist()))}\n  message B; mean answer F1 of the best cut of passage F1 {b1:.4f}, of a fixed depth of ten {f1[10]:.4f}")
            for name in D0:
                print(f"    {name}: {line(D1[name])}   | message B minus original: {line(D1[name] - D0[name])}")
            print("  depth: answer F1 original, message B | share of yes/no original, message B\n   " + "  ".join(f"{m}: {f0[m]:.3f} {f1[m]:.3f} | {y0[m]:.2f} {y1[m]:.2f};" for m in (0, 1, 2, 3, 5, 8, 10, 15, 20, 30)))
        print()


if __name__ == "__main__":
    generate(ARGS[0]) if STAGE == "generate" else report()
