"""Figure: overview of the pipeline and the main answer to each research question (Figure 1 of the manuscript).

Redraws the overview figure of the manuscript of 13 Dec 2026 with the same layout and with the texts that the
later experiments changed: the second learned model, the larger readers and the answer to RQ3 at matched cost.
The rule box says that the rule is fitted on labels or calibrated to prompt length, since Section 4.4 uses no labels.
The numbers written in the boxes are those of Tables 2, 3 and 6 of the manuscript.

Usage: python p75b_figure_overview_600dpi.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent; INK, EDGE, FILL, BLUE, BLUEFILL = "#000000", "#374151", "#f3f4f6", "#1d4ed8", "#dfeafb"
fig = plt.figure(figsize=(15.9, 9.02)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 159); ax.set_ylim(0, 90.2); ax.axis("off")


def box(x, y, w, h, text, size=19, fill=FILL, edge=EDGE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8", facecolor=fill, edgecolor=edge, linewidth=2.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.25)


def arrow(a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="->", mutation_scale=28, linewidth=2.6, color=EDGE, shrinkA=0, shrinkB=0))


TOP = [(3, 21.5, "Query"), (29.5, 24.5, "BM25\n200 candidates"), (59, 27.5, "Cross-encoder\nscores\n$s_1 \\geq s_2 \\geq$ ... $\\geq s_N$"), (91.5, 31, "Truncation rule\nkeeps the first $k$\n(fitted on labels or\ncalibrated to length)"), (127.5, 28.5, "LLM reader\n(Qwen2.5-7B,\nPhi-3.5-mini,\ntwo larger models)")]
for i, (x, w, text) in enumerate(TOP):
    box(x, 64.8, w, 14.8, text, size=18 if i == 4 else 19, fill=BLUEFILL if i == 3 else FILL, edge=BLUE if i == 3 else EDGE)
    if i:
        arrow((TOP[i - 1][0] + TOP[i - 1][1] + 1, 72.2), (x - 0.4, 72.2))
ax.text(107, 84.0, "fixed depth  |  raw score  |  ratio\nmargin $s_1 - s_i \\leq \\delta$  |  range  |  Choppy, AttnCut (learned)", ha="center", va="center", fontsize=17.5, color=BLUE, linespacing=1.3)
BOTTOM = [(3, "RQ1  Which rule works best\nwith ten labels?\n\nSubtracting the top score beats a\nfitted fixed depth on average:\n+1.2 to +1.8 points of passage F1\n(margin), +1.5 to +2.6 (range).\nLearned models first exceed the\nmargin rule fitted with 10 at\n30 (AttnCut) and 100 (Choppy)\nlabeled queries."),
          (55, "RQ2  Why does it help?\n\nThe score level shifts between\nqueries and follows the top score\nonly in part (median slope\n0.58 to 0.77)."),
          (107, "RQ3  Does it help the reader?\n\nA cut fitted on passage F1 keeps\nabout 2 passages, with lower mean\nanswer F1 than ten in 7 of 8 settings.\nCalibrated to prompt length on\nHotpotQA, a threshold helped with\nbge-reranker-v2-m3 for two of three\nreaders (+0.011 and +0.009 answer F1).")]
for x, text in BOTTOM:
    box(x, 4, 49.5, 37.6, text, size=16.5, fill="#ffffff")
for x in (28.5, 80.5, 131):
    arrow((106.5 if x < 107 else 107.5, 64.4), (x, 42.3))
fig.savefig(HERE / "fig_overview_600dpi.png", dpi=600); print("fig_overview_600dpi.png written")
