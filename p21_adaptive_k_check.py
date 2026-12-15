"""Largest-gap rule with and without the buffer of Adaptive-k, against few-label threshold rules (exploratory).

Adaptive-k (Taguchi et al., EMNLP 2025) keeps the passages before the largest gap between
consecutive scores, searched in the first 90 % of the list, plus a buffer of B = 5 further passages.
The table compares the rule without buffer, with B = 5, and the threshold on the drop from the top
score fitted on 5 or 10 labelled queries (200 random draws, evaluated on the remaining queries).
Run with ``--r-in-pool`` to count as R only the relevant passages among the candidates, as the
truncation literature does.
"""
import sys

import numpy as np
from scipy.stats import ttest_rel

argv = sys.argv[1:]; sys.argv = [sys.argv[0]] + argv
import p19_robustness_transfer as P  # noqa: E402

DRAWS = 200
print("\npercent of oracle | maxgap, Adaptive-k (B=5), fixed depth n=5, drop n=5, drop n=10 | drop(n=10) - Adaptive-k: mean dF1 over draws, share of draws with drop better")
tot = []
for name, (S, C) in P.D.items():
    nq = len(S); idx = np.arange(nq); g = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1); V = -(S[:, :1] - S)
    f_gap, f_ak = C[idx, g], C[idx, np.minimum(g + 5, P.N - 1)]
    res = {5: [], 10: []}; fx = []; orc = []; dif = []
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq)
        for n in (5, 10):
            tr, te = perm[:n], perm[n:]; f = C[te][np.arange(len(te)), P.cut(V[te], P.fit(V[tr], C[tr]))]; res[n].append(f.mean())
            if n == 5:
                fx.append(C[te, C[tr].mean(0).argmax()].mean()); orc.append(C[te].max(1).mean())
            else:
                dif.append(f.mean() - f_ak[te].mean())
    o = C.max(1).mean(); r = [100 * f_gap.mean() / o, 100 * f_ak.mean() / o, 100 * np.mean(fx) / np.mean(orc), 100 * np.mean(res[5]) / np.mean(orc), 100 * np.mean(res[10]) / o]
    tot.append(r)
    print(f"  {name:16s} n={nq:4d} | {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f} {r[3]:5.1f} {r[4]:5.1f} | {np.mean(dif):+.4f}, {100 * np.mean(np.array(dif) > 0):.0f} %")
t = np.mean(tot, 0); print(f"  {'macro-average':16s}        | {t[0]:5.1f} {t[1]:5.1f} {t[2]:5.1f} {t[3]:5.1f} {t[4]:5.1f}")
