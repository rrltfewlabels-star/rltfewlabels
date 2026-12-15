"""Check the oracle shown in Table 3 against raw labels and cached answers.

No experiment code is imported. No answer is generated. The oracle is the
smallest F1-optimal cut in 1..30, as defined by p55 and the current caption.
Paired bootstrap comparisons are descriptive checks of the manuscript's count,
not a new confirmatory experiment. Also checks one counterexample to the current
conclusion, the passage-F1 margin on NQ/bge-m3/Phi at its closest fixed token cost.
"""
import collections
import json
import re
import string
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = Path.home() / "replica_cohen"
CAP = 30
BOOT = 10000


def tokens(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return [w for w in text.split() if w not in ("a", "an", "the")]


def score(pred, gold):
    p, g = tokens(pred), tokens(gold)
    if " ".join(p) in ("yes", "no", "noanswer") or " ".join(g) in ("yes", "no", "noanswer"):
        return float(p == g)
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 2 * common / (len(p) + len(g)) if common else 0.0


def bootstrap(difference):
    rng = np.random.RandomState(0)
    draws = np.concatenate([
        difference[rng.randint(0, len(difference), (500, len(difference)))].mean(1)
        for _ in range(BOOT // 500)
    ])
    p = max(1 / BOOT, min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))
    return np.quantile(draws, [0.025, 0.975]), p


def ranked(data, rr, query_ids):
    path = ROOT / "ood2" / f"out_{rr}" / f"{data}_s1_candidates.csv"
    frame = pd.read_csv(path, usecols=["query_id", "ce_deterministic", "cand_rank_bm25", "rel"], dtype={"query_id": str})
    result = {}
    for q, group in frame[frame.query_id.isin(query_ids)].groupby("query_id", sort=False):
        group = group.sort_values(["ce_deterministic", "cand_rank_bm25"], ascending=[False, True], kind="stable")
        s = group.ce_deterministic.to_numpy(float)
        result[q] = (s[0] - s, (group.rel.to_numpy(float) >= 1).astype(float))
    return result


print("Table 3 control, raw-data recomputation. Smallest optimal cut in 1..30.", flush=True)
results = []
passes = failures = 0
for data in ("hotpotqa", "nq"):
    for rr in ("minilm6", "bgem3"):
        directory = ROOT / "ragv" / f"{data}__{rr}"
        plan = json.loads((directory / "plan.json").read_text())["queries"]
        labels = ranked(data, rr, {q["qid"] for q in plan})
        D = np.stack([labels[q["qid"]][0] for q in plan])
        Y = np.stack([labels[q["qid"]][1] for q in plan])
        F = 2 * np.cumsum(Y, axis=1) / (np.arange(1, 201) + Y.sum(1, keepdims=True))
        cuts = F[:, :CAP].argmax(1) + 1
        for reader in ("qwen7b", "phi35"):
            answers = {(r["qid"], r["k"]): r for r in map(json.loads, (directory / f"answers_{reader}.jsonl").open())}
            AF = np.array([[max(score(answers[(q["qid"], k)]["answer"], g) for g in q["gold"]) for k in range(CAP + 1)] for q in plan])
            TK = np.array([[answers[(q["qid"], k)]["tokens"] for k in range(CAP + 1)] for q in plan])
            oracle = AF[np.arange(len(plan)), cuts]
            stated = next(l for l in (OUT / f"p55_{data}_{rr}_{reader}.txt").read_text().splitlines() if l.startswith("best cut of passage F1")).split()
            target_f1, target_k = float(stated[5]), float(stated[7])
            ok = abs(oracle.mean() - target_f1) <= 0.00005 + 1e-10 and abs(cuts.mean() - target_k) <= 0.005 + 1e-10
            passes += int(ok)
            failures += int(not ok)
            difference = oracle - AF[:, 10]
            interval, p = bootstrap(difference)
            results.append((data, rr, reader, difference.mean(), interval[0], interval[1], p))
            print(f"[{'PASS' if ok else 'FAIL'}] {data}/{rr}/{reader}: F1 {oracle.mean():.6f} vs p55 {target_f1:.4f}; k {cuts.mean():.6f} vs p55 {target_k:.2f}; minus fixed10 {difference.mean():+.6f} [{interval[0]:+.6f}, {interval[1]:+.6f}], p={p:.4f}", flush=True)
            if (data, rr, reader) == ("nq", "bgem3", "phi35"):
                total, count, total_k, total_t = (np.zeros(len(plan)) for _ in range(4))
                for draw in range(200):
                    permutation = np.random.RandomState(draw).permutation(len(plan))
                    tr, te = permutation[:10], permutation[10:]
                    thresholds = np.unique(D[tr])
                    training_cuts = np.maximum(np.stack([np.searchsorted(d, thresholds, side="right") for d in D[tr]]), 1)
                    values = np.take_along_axis(F[tr], training_cuts - 1, axis=1).mean(0)
                    threshold = thresholds[np.argmax(np.round(values, 12))]
                    chosen = np.minimum(np.maximum((D[te] <= threshold).sum(1), 1), CAP)
                    total[te] += AF[te, chosen]
                    total_k[te] += chosen
                    total_t[te] += TK[te, chosen]
                    count[te] += 1
                margin = total / count
                closest = int(np.abs(TK[:, 1:].mean(0) - (total_t / count).mean()).argmin()) + 1
                interval_m, p_m = bootstrap(margin - AF[:, closest])
                print(f"[COUNTEREXAMPLE] NQ/bge-m3/Phi, margin fitted on passage F1: F1 {margin.mean():.6f}, mean k {(total_k / count).mean():.6f}, tokens {(total_t / count).mean():.6f}; closest fixed k={closest}, tokens {TK[:, closest].mean():.6f}, F1 {AF[:, closest].mean():.6f}; difference {(margin - AF[:, closest]).mean():+.6f} [{interval_m[0]:+.6f}, {interval_m[1]:+.6f}], p={p_m:.4f}", flush=True)

p_values = np.array([r[-1] for r in results])
order = p_values.argsort()
adjusted = np.empty(len(results))
largest = 0.0
for rank, i in enumerate(order):
    largest = max(largest, min(1.0, (len(results) - rank) * p_values[i]))
    adjusted[i] = largest
print("\nHolm over the eight descriptive oracle comparisons", flush=True)
for r, p in zip(results, adjusted):
    print(f"{r[0]}/{r[1]}/{r[2]}: adjusted p={p:.4f}")
print(f"Positive means {sum(r[3] > 0 for r in results)}/{len(results)}; unadjusted p<0.05 {int((p_values < 0.05).sum())}/{len(results)}; Holm p<0.05 {int((adjusted < 0.05).sum())}/{len(results)}")
print(f"p55 oracle means checked: {passes} PASS, {failures} FAIL")
