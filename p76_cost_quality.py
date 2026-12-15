"""Answer quality against prompt cost: every rule next to the curve of fixed depths
(implements p76_NOTA_2026-12-15.md; exploratory).

Uses the stored answers and prompt tokens for every depth of a p49 configuration and the draws and fitting of p50.
Prints one table per reader and writes the values to out/p76_values_<collection>_<re-ranker>.json for the figure.

Usage: python p76_cost_quality.py hotpotqa|nq minilm6|bgem3
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; sys.argv = [sys.argv[0], "report", sys.argv[1], sys.argv[2]]
import p34_rag_answers as base  # noqa: E402
import p49_rag_variants as v  # noqa: E402

N, CAP, BOOT, DRAWS, NL = v.N, v.CAP, v.BOOT, 200, 10
BUDGETS = (2, 3, 5, 8, 10, 15)
OUT = Path(__file__).resolve().parent / "out"


def calibrated(V, m):
    """Cuts of the threshold on V that delivers m passages on average, found on a grid of the observed values."""
    grid = np.quantile(np.unique(V[:, :CAP]), np.linspace(0, 1, 4000))
    return v.cut(V, grid[np.abs(np.array([v.cut(V, t).mean() for t in grid]) - m).argmin()])


def fitted(V, G, AF, TK):
    """Per-query answer F1, tokens and passages of a threshold fitted on G with ten queries, averaged over the draws."""
    nq = len(V); a, t, k, cnt = (np.zeros(nq) for _ in range(4))
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]
        c = v.cut(V, base.fit(V[tr], G[tr]))[te]
        a[te] += AF[te, c]; t[te] += TK[te, c]; k[te] += c; cnt[te] += 1
    return a / cnt, t / cnt, k / cnt


def main():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); nq = len(P["queries"]); rows = np.arange(nq)
    G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S = np.stack([G[q["qid"]][1] for q in P["queries"]]); Y = np.stack([G[q["qid"]][2] for q in P["queries"]])
    hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1)
    FB = {b: (1 + b * b) * hits / (k + b * b * R) for b in (1, 3)}
    D = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}
    gap = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)
    free = {"largest gap": gap + 1, "Adaptive-k": np.minimum(gap + 6, N)}
    oracle = FB[1][:, :CAP].argmax(1) + 1
    idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq)); values = {}
    for tag in ("qwen7b", "phi35"):
        A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.W / f"answers_{tag}.jsonl"))}
        AF = np.array([[max(base.answer_f1(A[(q["qid"], m)]["answer"], x) for x in q["gold"]) for m in range(CAP + 1)] for q in P["queries"]])
        TK = np.array([[A[(q["qid"], m)]["tokens"] for m in range(CAP + 1)] for q in P["queries"]], float)
        curve_f, curve_t = AF[:, 1:].mean(0), TK[:, 1:].mean(0)
        points = {}
        for r in D:
            for b in FB:
                points[f"{r} (F{b}), 10 labels"] = fitted(D[r], FB[b], AF, TK) + ("",)
        for r in D:
            for m in BUDGETS:
                c = calibrated(D[r], m); points[f"{r}, {m} on average"] = (AF[rows, c], TK[rows, c], c.astype(float), "")
        for name, c in free.items():
            cc = np.minimum(c, CAP); points[name] = (AF[rows, cc], TK[rows, cc], cc.astype(float), f"{100 * (c > CAP).mean():.1f} % at the cap")
        points["best cut of passage F1"] = (AF[rows, oracle], TK[rows, oracle], oracle.astype(float), "uses the labels of the query")
        best = int(curve_f.argmax()) + 1
        print(f"\n{v.DATA}, re-ranker {v.RR}, reader {tag}, {nq} queries; fixed depth 10: {curve_f[9]:.4f} at {curve_t[9]:.0f} tokens; "
              f"highest fixed depth on these queries: {best} ({curve_f[best - 1]:.4f} at {curve_t[best - 1]:.0f} tokens)")
        print(f"{'point':28s} {'passages':>8s} {'tokens':>7s} {'answer F1':>9s} | nearest fixed depth: k tokens answer F1 | difference [95 % interval] | curve at the same tokens, difference")
        rec = {"fixed": {"tokens": curve_t.tolist(), "f1": curve_f.tolist()}, "points": {}, "best_fixed": best}
        for name, (a, t, kk, note) in points.items():
            m = int(np.abs(curve_t - t.mean()).argmin()) + 1; d = a - AF[:, m]; boot = d[idx].mean(1)
            interp = float(np.interp(t.mean(), curve_t, curve_f))
            print(f"{name:28s} {kk.mean():8.2f} {t.mean():7.0f} {a.mean():9.4f} | {m:2d} {curve_t[m - 1]:6.0f} {curve_f[m - 1]:.4f} | "
                  f"{d.mean():+.4f} [{np.percentile(boot, 2.5):+.4f}; {np.percentile(boot, 97.5):+.4f}] | {interp:.4f} {a.mean() - interp:+.4f}" + (f"  ({note})" if note else ""))
            rec["points"][name] = {"passages": float(kk.mean()), "tokens": float(t.mean()), "f1": float(a.mean()), "nearest": m, "diff": float(d.mean()),
                                   "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)), "interp": interp}
        values[tag] = rec
    json.dump(values, open(OUT / f"p76_values_{v.DATA}_{v.RR}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
