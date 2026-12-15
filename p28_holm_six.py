"""Holm correction over the six primary tests of a three-re-ranker confirmation.

The few-label script prints, per re-ranker, the macro-average differences with their bootstrap p-values
and a Holm correction over the two tests it calls primary.  The pre-specifications p27 and p28 define
two primary comparisons per re-ranker, hence six tests in one family.  This script reads the three
output files of a confirmation, takes the two comparisons named on the command line and prints the
Holm-adjusted p-values over the six.

Usage: python p28_holm_six.py <prefix> "<a> - <b>" "<c> - <d>"
       python p28_holm_six.py p28_confirmation "range(10) - fixed(10)" "range(10) - drop(10)"
       python p28_holm_six.py p27_confirmation "drop(10) - fixed(10)" "drop(10) - adaptive-k"
"""
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
prefix, comparisons = sys.argv[1], sys.argv[2:4]
tests = []
for tag, label in (("out", "BERT-L2"), ("out_minilm6", "MiniLM-L6"), ("out_bgebase", "bge-reranker-base")):
    text = (OUT / f"{prefix}_{tag}.txt").read_text()
    for c in comparisons:
        m = re.search(re.escape(c) + r": ([+-][\d.]+) \[([+-][\d.]+); ([+-][\d.]+)\], p=([\d.]+), positive in (\d+/\d+)", text)
        tests.append((label, c, float(m.group(1)), m.group(2), m.group(3), float(m.group(4)), m.group(5)))
order = sorted(range(len(tests)), key=lambda i: tests[i][5]); adj = [0.0] * len(tests); running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(tests) - rank) * tests[i][5])); adj[i] = running
print(f"{prefix}: Holm over {len(tests)} primary tests (bootstrap p-values, floor 0.0001)")
for t, a in zip(tests, adj):
    print(f"  {t[0]:18s} {t[1]:24s} {t[2]:+.4f} [{t[3]}; {t[4]}]  p={t[5]:.4f}  Holm p={a:.4f}  positive in {t[6]}  {'confirmed' if a < 0.05 and t[2] > 0 else 'not confirmed'}")
