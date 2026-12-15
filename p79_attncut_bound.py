"""Upper bound of the adapted AttnCut: the best test checkpoint of every run, from the stored files of p65.

The manuscript reports this control for Choppy (column "bound" of Table 4) and not for AttnCut.  For every stored
run this script takes the recipe selected by cross-validation with the tie-breaking rule of the plan, which must
reproduce the cross-validated column of Table 4, and the highest test F1 over the fifteen stored recipes (three
learning rates, five epochs), which is chosen on the test queries and is therefore not a deployable model.
Nothing is trained.  Retrospective and descriptive.

Usage: python p79_attncut_bound.py > out/p79_attncut_bound.txt
"""
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def recipes(d):
    return {(float(k.split("/")[0]), int(k.split("/")[1])): v for k, v in d.items()}


for rr in ("minilm6", "bgem3"):
    R = [json.loads(line) for line in open(HERE / "out" / f"p65_attncut_cv_{rr}.jsonl")]
    print(f"re-ranker {rr}: percent of the oracle F1, macro-average over five collections, mean of five training sets")
    print(f"{'n':>4s} {'margin':>7s} {'AttnCut CV':>11s} {'AttnCut bound':>14s} {'bound - margin':>15s}")
    for n in (10, 30, 100, 300):
        by = collections.defaultdict(list)
        for r in R:
            if r["n"] == n:
                val, test = recipes(r["validation"]), recipes(r["test checkpoints"])
                chosen = max(val, key=lambda x: (round(val[x], 9), -x[1], -x[0]))
                by[r["collection"]].append((test[chosen], max(test.values()), r["margin"], r["oracle"]))
        pct = lambda i: sum(100 * sum(v[i] for v in runs) / sum(v[3] for v in runs) for runs in by.values()) / len(by)
        print(f"{n:4d} {pct(2):7.2f} {pct(0):11.2f} {pct(1):14.2f} {pct(1) - pct(2):+15.2f}")
    print()
