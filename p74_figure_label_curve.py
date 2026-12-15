"""Figure: percent of the oracle F1 against the number of labeled queries, margin rule and two learned models.

One panel per re-ranker.  Every value is the macro-average over five collections and five training sets and is
read from stored reports, nothing is recomputed: the margin rule and AttnCut (adapted to score inputs,
cross-validated recipe, tie-breaking rule of the plan) from out/p65b_tiebreak_<re-ranker>.txt, and Choppy
(cross-validated recipe) from out/p59_choppy_cv_<re-ranker>.txt.  The values drawn are printed, so that they can
be compared with Table 3 of the manuscript.

Usage: python p74_figure_label_curve.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; NS = (10, 30, 100, 300); INK, MUTED = "#191919", "#666666"
SERIES = (("Margin rule", "#257de0", "o", "-"), ("Choppy", "#f47230", "s", "--"), ("AttnCut", "#00b894", "^", ":"))


def read(rr):
    """Macro-averages by number of labeled queries: margin, Choppy and AttnCut."""
    a = (OUT / f"p65b_tiebreak_{rr}.txt").read_text().split("macro-average over the collections")[1]; b = (OUT / f"p59_choppy_cv_{rr}.txt").read_text().split("macro-average over the 5 collections")[1]
    A = {int(m[0]): (float(m[1]), float(m[3])) for m in re.findall(r"^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+[-+]", a, flags=re.M)}
    B = {int(m[0]): (float(m[2]), float(m[5])) for m in re.findall(r"^(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", b, flags=re.M)}
    assert all(abs(A[n][0] - B[n][0]) < 0.06 for n in NS), "the margin rule of the two reports must agree"
    return [[A[n][0] for n in NS], [B[n][1] for n in NS], [A[n][1] for n in NS]]


plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3), constrained_layout=True, sharey=True)
for ax, (rr, title) in zip(axes, (("minilm6", "MiniLM-L6"), ("bgem3", "bge-reranker-v2-m3"))):
    Y = read(rr); print(rr, {s[0]: y for s, y in zip(SERIES, Y)})
    for (name, color, marker, style), y in zip(SERIES, Y):
        ax.plot(range(len(NS)), y, style, color=color, marker=marker, markersize=5, linewidth=1.6, markeredgecolor="white", markeredgewidth=0.8, label=name)
    ax.set_xticks(range(len(NS))); ax.set_xticklabels(NS); ax.set_title(title, fontsize=9, color=INK); ax.set_xlabel("labeled queries, $n$"); ax.grid(axis="y", color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("percent of the oracle F1"); axes[1].legend(frameon=False, loc="lower right", fontsize=8, handlelength=3)
fig.savefig(HERE / "fig_label_curve.png", dpi=300); fig.savefig(HERE / "fig_label_curve.pdf"); print("fig_label_curve.png and .pdf written")
