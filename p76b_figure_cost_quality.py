"""Figure: mean answer F1 against mean prompt tokens, the rules next to the curve of fixed depths.

One panel per configuration of Table 4 of the manuscript.  Every value is read from the files written by
p76_cost_quality.py (out/p76_values_<collection>_<re-ranker>.json), nothing is recomputed.  The grey line joins the
fixed depths from 1 to 30 and is a guide between tested depths, not a policy that was run.  The blue line joins the
margin thresholds calibrated without labels to 2, 3, 5, 8, 10 and 15 passages on average.  The markers are the margin
rule fitted with ten labeled queries on passage F1 and on passage F3, Adaptive-k, and the cut that maximizes the
passage F1 of each query, which uses the labels of the evaluated query.

Usage: python p76b_figure_cost_quality.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; INK, MUTED = "#191919", "#666666"
BUDGETS = (2, 3, 5, 8, 10, 15)
MARKS = (("margin (F1), 10 labels", "margin fitted on passage F1", "#257de0", "o"), ("margin (F3), 10 labels", "margin fitted on passage F3", "#257de0", "s"),
         ("Adaptive-k", "Adaptive-k", "#00b894", "^"), ("best cut of passage F1", "best cut per query (uses labels)", "#f47230", "*"))
PANELS = [(d, r, t) for d in ("hotpotqa", "nq") for r in ("minilm6", "bgem3") for t in ("qwen7b", "phi35")]
NAMES = {"hotpotqa": "HotpotQA", "nq": "NQ", "minilm6": "MiniLM-L6", "bgem3": "bge-v2-m3", "qwen7b": "Qwen2.5-7B", "phi35": "Phi-3.5-mini"}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9), constrained_layout=True)
for ax, (d, r, t) in zip(axes.ravel(), PANELS):
    rec = json.load(open(OUT / f"p76_values_{d}_{r}.json"))[t]; P = rec["points"]
    ax.plot(rec["fixed"]["tokens"], rec["fixed"]["f1"], "-", color="#9a9a9a", linewidth=1.2, marker="o", markersize=2.2, label="fixed depth, 1 to 30", zorder=1)
    ax.plot([P[f"margin, {m} on average"]["tokens"] for m in BUDGETS], [P[f"margin, {m} on average"]["f1"] for m in BUDGETS], "--", color="#257de0", linewidth=1.1,
            marker="D", markersize=2.8, label="margin threshold, 2 to 15 on average", zorder=2)
    for key, label, color, marker in MARKS:
        ax.plot(P[key]["tokens"], P[key]["f1"], linestyle="none", color=color, marker=marker, markersize=9 if marker == "*" else 5.5, markeredgecolor="white", markeredgewidth=0.7, label=label, zorder=3)
    ax.set_xscale("log"); ax.set_xticks([200, 500, 1000, 2000, 4000]); ax.set_xticklabels(["200", "500", "1k", "2k", "4k"]); ax.minorticks_off()
    ax.set_title(f"{NAMES[d]}, {NAMES[r]}\n{NAMES[t]}", fontsize=7.5, color=INK); ax.grid(axis="y", color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("mean prompt tokens")
for ax in axes[:, 0]:
    ax.set_ylabel("answer F1")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5, handlelength=2.2, columnspacing=1.4)
fig.savefig(HERE / "fig_cost_quality.png", dpi=300); fig.savefig(HERE / "fig_cost_quality_600dpi.png", dpi=600); print("written", HERE / "fig_cost_quality.png")
