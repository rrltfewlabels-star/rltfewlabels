"""Choppy with the training epoch chosen on the other collections (retrospective control, see p60_NOTA_2026-12-02.md).

Reads the per-epoch test F1 stored by p51 / p52 and, for every target collection and number of labelled
queries, takes the epoch that is best on average over the other four collections.  Prints the percent of
the oracle of Choppy at that epoch next to the rules fitted on the same queries.

Usage: python p60_choppy_epoch_transfer.py > out/p60_choppy_epoch_transfer.txt
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "out"; SIZES, EPOCHS = (10, 30, 100), ("25", "50", "100", "200", "300")
for name, f in (("MiniLM-L6", "p51_choppy_label_curve.jsonl"), ("bge-reranker-v2-m3", "p52_choppy_label_curve_bgem3.jsonl")):
    if not (OUT / f).exists():
        print(f"{name}: {f} missing"); continue
    R = pd.DataFrame(map(json.loads, open(OUT / f))); cols = sorted(R["collection"].unique(), key=list(R["collection"]).index)
    if len(cols) < 5 or any(len(R[(R["collection"] == c) & (R["n"] == n)]) != 5 for c in cols for n in SIZES):
        print(f"{name}: incomplete ({len(R)} runs), skipped\n"); continue
    print(f"{name}: percent of the oracle F1 on the test queries, mean of five training sets")
    for model in ("choppy-shape", "choppy-D"):
        print(f"  {model}\n  {'collection':16s} {'n':>4s} {'fixed':>6s} {'margin':>7s} {'range':>6s} {'300 ep.':>8s} {'transferred':>12s} {'(epoch)':>8s} {'best on test':>13s} {'margin, n=10':>13s}")
        macro = {n: [] for n in SIZES}
        for n in SIZES:
            P = {c: {e: 100 * (R[(R["collection"] == c) & (R["n"] == n)].apply(lambda r: r[model + " checkpoints"][e] / r["oracle"], axis=1)).mean() for e in EPOCHS} for c in cols}
            for c in cols:
                others = {e: sum(P[o][e] for o in cols if o != c) / 4 for e in EPOCHS}; e = max(EPOCHS, key=lambda x: (round(others[x], 9), -int(x)))
                g = R[(R["collection"] == c) & (R["n"] == n)]; pct = lambda col, g=g: 100 * (g[col] / g["oracle"]).mean(); g10 = R[(R["collection"] == c) & (R["n"] == 10)]
                row = (pct("fixed"), pct("margin"), pct("range"), P[c]["300"], P[c][e], max(P[c].values()), 100 * (g10["margin"] / g10["oracle"]).mean()); macro[n].append(row)
                print(f"  {c:16s} {n:4d} {row[0]:6.1f} {row[1]:7.1f} {row[2]:6.1f} {row[3]:8.1f} {row[4]:12.1f} {e:>8s} {row[5]:13.1f} {row[6]:13.1f}")
        for n in SIZES:
            m = [sum(r[i] for r in macro[n]) / 5 for i in range(7)]
            print(f"  {'macro-average':16s} {n:4d} {m[0]:6.1f} {m[1]:7.1f} {m[2]:6.1f} {m[3]:8.1f} {m[4]:12.1f} {'':>8s} {m[5]:13.1f} {m[6]:13.1f}")
    print()
