"""Figure: the score at the best cut against the top score, two collections in one figure (one re-ranker).

Same quantities as p41_figure_shift.py, which draws one collection per file: for every query the F1-optimal cut
is located and two values are read there, the raw score of the last passage delivered and its drop from the top
score.  Rows: the two collections; left column: the score at the best cut against the top score of the query;
right column: the drop against the top score.  The fitted slope and R2 of each panel are printed, so that the
numbers quoted in the text can be read from the output of this script.

Usage: python p41b_figure_shift_pair.py [first collection] [second collection] [scores directory]
       (default: bioasq trec-news-all out_minilm6)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path.home() / "replica_cohen"; HERE = Path(__file__).resolve().parent; N = 200
NAMES = sys.argv[1:3] if len(sys.argv) > 2 else ["bioasq", "trec-news-all"]; TAG = sys.argv[3] if len(sys.argv) > 3 else "out_minilm6"
LABEL = {"bioasq": "BioASQ", "trec-news-all": "TREC-News"}; INK, MUTED, BLUE = "#191919", "#666666", "#257de0"


def at_best_cut(name):
    """Top score and score at the F1-optimal cut of every query with a relevant candidate."""
    path = next(p for r in ("ood2", "ood3", "ood4", "ood5") for p in (H / r / TAG).glob(f"{name}_s1_candidates.csv"))
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); top, thr = [], []
    for _, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); s = det[o]; y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            k = int((2 * np.cumsum(y) / (np.arange(1, N + 1) + y.sum())).argmax()); top.append(s[0]); thr.append(s[k])
    return np.array(top), np.array(thr)


plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
fig, axes = plt.subplots(2, 2, figsize=(6.0, 3.5), constrained_layout=True, sharex="row")
for row, name in zip(axes, NAMES):
    top, thr = at_best_cut(name); show = np.random.RandomState(0).permutation(len(top))[:600]
    for ax, yv, ylabel in ((row[0], thr, "score at the best cut"), (row[1], top - thr, "drop at the best cut")):
        b, a = np.polyfit(top, yv, 1); r2 = np.corrcoef(top, yv)[0, 1] ** 2; xs = np.array([top.min(), top.max()])
        ax.scatter(top[show], yv[show], s=6, color=BLUE, alpha=0.35, linewidths=0); ax.plot(xs, a + b * xs, color=INK, linewidth=1.2)
        ax.set_ylabel(ylabel); ax.set_title(f"{LABEL.get(name, name)}: slope {b:+.2f}, $R^2$ = {r2:.2f}", fontsize=9, color=INK, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(color="#e6e6e6", linewidth=0.5); ax.set_axisbelow(True)
        print(f"{name} {TAG} {ylabel}: slope {b:+.3f}, R2 {r2:.3f}, {len(top)} queries")
for ax in axes[1]:
    ax.set_xlabel("top score of the query, $s_1$")
for out in (HERE / "figures" / f"shift_pair_{TAG}", HERE / "pakdd" / "paper" / "generated" / f"shift_pair_{TAG}"):
    fig.savefig(out.with_suffix(".pdf")); print("saved", out.with_suffix(".pdf"))
