"""Holm adjustment of the primary test of p53 over the configurations, as its plan requires.

Reads the unadjusted p-values of the rule S2 against a fixed depth of ten from
out/p53_answer_stability.txt (one block per configuration) and prints them with the Holm-adjusted
values.  See p53_NOTA_2026-12-02.md.

Usage: python p53b_holm.py > out/p53b_holm.txt
"""
import re
from pathlib import Path

text = (Path(__file__).resolve().parent / "out" / "p53_answer_stability.txt").read_text(); rows = []
for block in text.strip().split("\n\n"):
    head = re.match(r"(\w+), \d+ queries, reader (\S+), re-ranker (\w+);", block); s2 = re.search(r"^S2\s+(\S+)\s+\S+\s+\S+\s+\S+\s+\S+\s+(\S+) \[(\S+); (\S+)\], p=(\S+)", block, re.M)
    rows.append((head.group(1), head.group(3), head.group(2).split("/")[-1], float(s2.group(2)), s2.group(3), s2.group(4), float(s2.group(5))))
order = sorted(range(len(rows)), key=lambda i: rows[i][6]); adj = [0.0] * len(rows); top = 0.0
for rank, i in enumerate(order):
    top = max(top, min(1.0, (len(rows) - rank) * rows[i][6])); adj[i] = top
print(f"S2 (stop at the first repeated answer) minus a fixed depth of ten, answer F1; Holm over the {len(rows)} configurations")
print(f"{'collection':10s} {'re-ranker':9s} {'reader':24s} {'difference':>10s} {'95 % interval':>20s} {'p':>8s} {'Holm p':>8s}")
for (d, rr, rd, o, lo, hi, p), h in zip(rows, adj):
    print(f"{d:10s} {rr:9s} {rd:24s} {o:+10.4f} {'[' + lo + '; ' + hi + ']':>20s} {p:8.4f} {h:8.4f}")
