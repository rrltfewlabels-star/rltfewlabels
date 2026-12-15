"""Figure: the best cut of a query follows its top score (one collection, one re-ranker).

For every query the F1-optimal cut is located and two quantities are read at that cut: the raw score of
the last delivered passage (the threshold an absolute rule would need for that query) and its drop from
the top score (the margin a top-anchored rule would need).  Left panel: the first against the top
score; right panel: the second against the top score.  A single threshold is a horizontal line in
either panel, so the rule works to the extent that the cloud is flat.

Usage: python p41_figure_shift.py [collection] [scores directory]     (default: nq out_minilm6)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path.home() / "replica_cohen"; N = 200; name = sys.argv[1] if len(sys.argv) > 1 else "nq"; tag = sys.argv[2] if len(sys.argv) > 2 else "out_minilm6"
path = next(p for r in ("ood2", "ood3", "ood4", "ood5") for p in (H / r / tag).glob(f"{name}_s1_candidates.csv"))
cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); top, thr = [], []
for _, g in cand.groupby("query_id", sort=False):
    det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); s = det[o]; y = (g["rel"].to_numpy()[o] >= 1).astype(float)
    if y.sum() > 0:
        k = int((2 * np.cumsum(y) / (np.arange(1, N + 1) + y.sum())).argmax()); top.append(s[0]); thr.append(s[k])
top, thr = np.array(top), np.array(thr); drop = top - thr; show = np.random.RandomState(0).permutation(len(top))[:600]
INK, MUTED, BLUE = "#191919", "#666666", "#257de0"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5), constrained_layout=True)
for ax, yv, ylabel, title in ((axes[0], thr, "score at the best cut", "(a) threshold an absolute rule needs"), (axes[1], drop, "drop from the top score at the best cut", "(b) margin a top-anchored rule needs")):
    b, a = np.polyfit(top, yv, 1); r2 = np.corrcoef(top, yv)[0, 1] ** 2; xs = np.array([top.min(), top.max()])
    ax.scatter(top[show], yv[show], s=7, color=BLUE, alpha=0.35, linewidths=0); ax.plot(xs, a + b * xs, color=INK, linewidth=1.2)
    ax.set_xlabel("top score of the query, $s_1$"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=8, color=INK, loc="left")
    ax.text(0.04, 0.93, f"slope {b:+.2f},  $R^2$ = {r2:.2f}", transform=ax.transAxes, color=INK, va="top")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.5); ax.set_axisbelow(True)
    print(f"{name} {tag} {ylabel}: slope {b:+.3f}, R2 {r2:.3f}, sd {yv.std():.3f}, {len(top)} queries")
out = Path(__file__).resolve().parent / "figures" / f"shift_{name}_{tag}"
fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=200); print("saved", out.with_suffix(".pdf"))
