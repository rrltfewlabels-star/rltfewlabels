"""Distribution over single draws of ten labelled queries of the gain of a rule over the fixed depth (descriptive).

Extends p45_label_budget.py, whose functions and draws are reused without change: for n = 10 and each of the 200
draws of a collection, the difference in mean passage F1 over the unlabelled queries between the rule fitted on
that draw and the fixed depth fitted on the same draw.  Reports, per re-ranker, the median and the 10th and 90th
percentiles of that difference (in points of F1), averaged over the 15 units as p45 does, and the share of draws
in which the rule is ahead.  Gate: that share must equal the one stored in out/p45_label_budget.csv.

Usage: python p67_draw_distribution.py
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import p45_label_budget as p

N_LABELLED = 10


def one(arg):
    label, outdir = arg; rows = []
    for conf, root, prefix in p.SETS:
        for path in sorted((p.H / root / outdir).glob("*_s1_candidates.csv")):
            name = path.name.split("_s1_")[0]; S, C = p.load(path); nq = len(S); V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}
            if nq < N_LABELLED + 20:
                continue
            m = {r: [] for r in ("fixed", "margin", "range")}
            for d in range(p.DRAWS):
                perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:N_LABELLED], perm[N_LABELLED:]; m["fixed"].append(C[te, C[tr].mean(0).argmax()].mean())
                for r in V:
                    m[r].append(C[te, np.maximum((V[r][te] >= p.fit(V[r][tr], C[tr])).sum(1), 1) - 1].mean())
            row = {"reranker": label, "unit": prefix.rstrip("-") if prefix and name.startswith(prefix) else name, "collection": name}
            for r in V:
                d = 100 * (np.array(m[r]) - np.array(m["fixed"])); row.update({f"{r} p10": np.percentile(d, 10), f"{r} median": np.median(d), f"{r} p90": np.percentile(d, 90), f"{r} mean": d.mean(), f"win_{r}": (d > 0).mean()})
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with Pool(3) as pool:
        R = pd.concat(pool.map(one, p.RERANKERS), ignore_index=True)
    out = Path(__file__).resolve().parent / "out"; R.to_csv(out / "p67_draw_distribution.csv", index=False)
    old = pd.read_csv(out / "p45_label_budget.csv"); old = old[old.n == N_LABELLED].merge(R, on=["reranker", "collection"], suffixes=(" (p45)", ""))
    print(f"gate: share of draws won equal to the value stored by p45 in {int(np.isclose(old['win_margin (p45)'], old['win_margin']).sum())} (margin) and {int(np.isclose(old['win_range (p45)'], old['win_range']).sum())} (range) of {len(old)} collections")
    print("\nrule minus fixed depth, both fitted on the same ten labelled queries, points of passage F1 over the unlabelled queries; 200 draws per collection, mean over units\nre-ranker           rule    units    p10  median    p90   mean  share of draws ahead")
    for label, _ in p.RERANKERS:
        g = R[R.reranker == label].groupby("unit").mean(numeric_only=True)
        for r in ("margin", "range"):
            print(f"{label:18s} {r:7s} {len(g):5d} {g[f'{r} p10'].mean():6.2f} {g[f'{r} median'].mean():7.2f} {g[f'{r} p90'].mean():6.2f} {g[f'{r} mean'].mean():6.2f} {g[f'win_{r}'].mean():8.2f}")
