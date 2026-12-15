"""Stopping when the answer of the reader stops changing (implements p53_PREESPECIFICACION.md).

Uses the answers of a p49 configuration for every number of passages.  Passages are added one at a
time; the procedure stops when the normalised answer repeats (rules S2, S3, G of the plan) and is
compared with a fixed depth of ten on answer F1 and on prompt tokens summed over the calls made.

Usage: READER=... python p53_answer_stability.py hotpotqa|nq minilm6|bgem3
"""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0], "report"] + sys.argv[1:3]
import p49_rag_variants as v  # noqa: E402

base, CAP, BOOT = v.base, 10, 10000


def stop(ans, grid, need):
    """Index in the grid of the first point whose answer equals the previous need - 1 answers; last point if none."""
    for i in range(need - 1, len(grid)):
        if all(ans[grid[i]] == ans[grid[i - j]] for j in range(1, need)):
            return i
    return len(grid) - 1


def main():
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.ANSWERS))}; nq = len(P["queries"])
    AF, TK, AN = np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1)), []
    for j, q in enumerate(P["queries"]):
        AN.append([base.norm(A[(q["qid"], m)]["answer"]) for m in range(CAP + 1)])
        for m in range(CAP + 1):
            a = A[(q["qid"], m)]; AF[j, m] = max(base.answer_f1(a["answer"], x) for x in q["gold"]); TK[j, m] = a["tokens"]
    idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq)); rows = np.arange(nq)

    def test(x, y):
        d = x - y; boot = d[idx].mean(1); return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
    print(f"{v.DATA}, {nq} queries, reader {v.READER}, re-ranker {v.RR}; fixed depth: " + "  ".join(f"{m}:{AF[:, m].mean():.4f}/{TK[:, m].mean():.0f}tok" for m in (1, 2, 3, 5, 10)))
    print(f"best k<=10 per question (bound): {AF[:, 1:].max(1).mean():.4f}")
    print(f"{'rule':5s} {'answer F1':>10s} {'final k':>8s} {'calls':>6s} {'summed tokens':>14s} {'at cap':>7s}   difference to k=10 [95 % interval], p   | fixed depth of closest cost: k, F1, difference")
    for name, grid, need in (("S2", list(range(1, CAP + 1)), 2), ("S3", list(range(1, CAP + 1)), 3), ("G", [1, 2, 3, 5, 10], 2)):
        s = np.array([stop(AN[j], grid, need) for j in range(nq)]); k = np.array(grid)[s]; f = AF[rows, k]; cost = np.array([TK[j, grid[: s[j] + 1]].sum() for j in range(nq)])
        capped = np.mean([s[j] == len(grid) - 1 and not all(AN[j][grid[-1]] == AN[j][grid[-1 - i]] for i in range(1, need)) for j in range(nq)])
        o, lo, hi, p = test(f, AF[:, CAP]); m = int(np.abs(TK[:, 1:].mean(0) - cost.mean()).argmin()) + 1; o2, lo2, hi2, p2 = test(f, AF[:, m])
        print(f"{name:5s} {f.mean():10.4f} {k.mean():8.2f} {(s + 1).mean():6.2f} {cost.mean():14.0f} {capped:7.3f}   {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}   | k={m}, {AF[:, m].mean():.4f}, {o2:+.4f} [{lo2:+.4f}; {hi2:+.4f}]")


if __name__ == "__main__":
    main()
