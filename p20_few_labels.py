"""How many labelled queries does a one-parameter cut-off rule need? (exploratory)

For each collection (seed 1) the parameter of each rule is fitted on n randomly drawn labelled
queries of that collection and evaluated on the remaining ones, 200 draws per n.  Rules: fixed depth,
threshold on the raw score, threshold on the drop from the top score.  The largest-gap rule needs
no labels and is the reference.  The table also lists the parameter fitted on all queries of each
collection, to show how much the best threshold differs between collections.
"""
import sys
from pathlib import Path

import numpy as np

sys.argv = [sys.argv[0]]
import p19_robustness_transfer as P  # noqa: E402  (loads the seven collections, relevance grade >= 2)

NS, DRAWS = (5, 10, 20, 40), 200
print("\nparameter fitted on all queries of each collection:")
for name, (S, C) in P.D.items():
    print(f"  {name:16s} n={len(S):4d}  best fixed depth {int(C.mean(0).argmax()) + 1:3d}  drop threshold {-P.fit(-(S[:, :1] - S), C):6.2f}  raw threshold {P.fit(S, C):6.2f}  mean relevant in pool {np.mean([c.max() > 0 for c in C]):.0f}")
print("\npercent of oracle on the held-out queries (mean over draws); maxgap needs no labels")
tot = {}
for name, (S, C) in P.D.items():
    nq = len(S); V = {"fixed": None, "raw": S, "drop": -(S[:, :1] - S)}; gap = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)
    line = f"  {name:16s} maxgap {100 * C[np.arange(nq), gap].mean() / C.max(1).mean():5.1f} |"
    for n in NS:
        if n >= nq - 5:
            continue
        acc = {v: [] for v in V}; orc = []
        for d in range(DRAWS):
            perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:n], perm[n:]; idx = np.arange(len(te))
            acc["fixed"].append(C[te, C[tr].mean(0).argmax()].mean()); orc.append(C[te].max(1).mean())
            for v in ("raw", "drop"):
                acc[v].append(C[te][idx, P.cut(V[v][te], P.fit(V[v][tr], C[tr]))].mean())
        r = {v: 100 * np.mean(a) / np.mean(orc) for v, a in acc.items()}; tot.setdefault(n, []).append(r)
        line += f" n={n:2d}: fixed {r['fixed']:5.1f} raw {r['raw']:5.1f} drop {r['drop']:5.1f} |"
    print(line)
