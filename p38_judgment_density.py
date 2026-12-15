"""Does the advantage over fixed depth depend on how densely a collection is judged? (descriptive)

Many BEIR collections have one or two judged relevant passages per query, so a cut after one or two
passages is nearly optimal for every rule.  The script splits the 15 units of the three confirmation
sets by the mean number of relevant passages among the 200 candidates (threshold 4) and reports, per
re-ranker, the percent of the oracle F1 of each rule and the difference range minus fixed, from the
per-query results of p30.  Because the split depends on the threshold (BioASQ has a mean of 3.96), the
difference is also listed per unit in order of density.

Usage: python p38_judgment_density.py
"""
from pathlib import Path

import pandas as pd

H = Path.home() / "replica_cohen"; OUT = Path(__file__).resolve().parent / "out"; RULES = ["maxgap", "fixed", "raw", "ratio", "drop", "range"]
dens = {}
for root in ("ood2", "ood3", "ood4"):
    for p in sorted((H / root / "out_minilm6").glob("*_s1_candidates.csv")):
        c = pd.read_csv(p, usecols=["query_id", "rel"], dtype={"query_id": str}); r = (c["rel"] >= 1).groupby(c["query_id"]).sum(); dens[p.name.split("_s1_")[0]] = r[r > 0].mean()
first = True; per_unit = {}
for tag, label in (("out", "BERT-L2"), ("out_minilm6", "MiniLM-L6"), ("out_bgebase", "bge-reranker-base")):
    R = pd.read_csv(OUT / f"p30_perquery_{tag}.csv"); u = R.groupby(["unit", "collection"])[["oracle"] + RULES].mean().reset_index(); u["R"] = u["collection"].map(dens)
    g = u.groupby("unit")[["oracle", "R"] + RULES].mean(); g["dense"] = g["R"] >= 4
    if first:
        print("mean relevant passages per query among the candidates, per unit:\n" + g["R"].round(1).sort_values().to_string() + "\n"); first = False
    per_unit[label] = g["range"] - g["fixed"]; dens_unit = g["R"]
    for name, sel in (("densely judged (mean R >= 4)", g["dense"]), ("sparsely judged (mean R < 4)", ~g["dense"])):
        s = g[sel]; pct = (100 * s[RULES].div(s["oracle"], axis=0)).mean(); d = s["range"] - s["fixed"]
        print(f"{label:18s} {name:30s} {len(s):2d} units | " + " ".join(f"{r} {pct[r]:.1f}" for r in RULES) + f" | range - fixed {d.mean():+.4f} F1, positive in {(d > 0).sum()}/{len(d)}")
T = pd.DataFrame(per_unit); T.insert(0, "mean R", dens_unit); T = T.sort_values("mean R")
print("\nrange minus fixed (F1) per unit, ordered by judgment density:\n" + T.round({"mean R": 1}).to_string(float_format=lambda x: f"{x:+.4f}" if abs(x) < 1 else f"{x:.1f}"))
print("Spearman correlation between mean R and the difference: " + ", ".join(f"{c} {T['mean R'].corr(T[c], method='spearman'):+.2f}" for c in T.columns[1:]))
