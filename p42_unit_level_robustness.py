"""Robustness of the advantage over fixed depth at the level of collections (descriptive).

The confirmations test the macro-average difference with a bootstrap over queries, which treats the
collections as fixed.  This script asks how much the result depends on which collections were drawn:
for range minus fixed and margin minus fixed, per re-ranker, it reports the difference per unit, a sign
test and a bootstrap over the 15 units, and the macro-average with each unit left out in turn, for the
pooled set and for each confirmation set.  Input: per-query results of p30.

Usage: python p42_unit_level_robustness.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

OUT = Path(__file__).resolve().parent / "out"; rng = np.random.RandomState(0)
for tag, label in (("out", "BERT-L2"), ("out_minilm6", "MiniLM-L6"), ("out_bgebase", "bge-reranker-base")):
    R = pd.read_csv(OUT / f"p30_perquery_{tag}.csv"); u = R.groupby(["conf", "unit", "collection"], sort=False)[["oracle", "fixed", "drop", "range", "maxgap"]].mean().groupby(level=["conf", "unit"], sort=False).mean()
    print(f"\n=== {label} ===")
    for a in ("range", "drop"):
        d = u[a] - u["fixed"]; boot = np.array([d.sample(len(d), replace=True, random_state=rng).mean() for _ in range(10000)]); loo = pd.Series({i: d.drop(i).mean() for i in d.index})
        print(f"{a} - fixed over {len(d)} units: mean {d.mean():+.4f}, median {d.median():+.4f}; positive in {(d > 0).sum()}/{len(d)} (sign test p={binomtest(int((d > 0).sum()), len(d)).pvalue:.4f}, Wilcoxon p={wilcoxon(d).pvalue:.4f}); bootstrap over units 95 % [{np.percentile(boot, 2.5):+.4f}; {np.percentile(boot, 97.5):+.4f}]")
        print(f"   leave one unit out: from {loo.min():+.4f} (without {loo.idxmin()[1]}) to {loo.max():+.4f} (without {loo.idxmax()[1]})")
        for conf in ("p22", "p27", "p28"):
            dc = d.loc[conf]; lc = pd.Series({i: dc.drop(i).mean() for i in dc.index}); print(f"   {conf}: mean {dc.mean():+.4f} over {len(dc)}; leave one out from {lc.min():+.4f} (without {lc.idxmin()}) to {lc.max():+.4f} (without {lc.idxmax()})")
    d = u["range"] - u["maxgap"]; print(f"range - maxgap over units: mean {d.mean():+.4f}, positive in {(d > 0).sum()}/{len(d)}, sign test p={binomtest(int((d > 0).sum()), len(d)).pvalue:.4f}")
