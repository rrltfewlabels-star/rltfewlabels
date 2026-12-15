"""Quality against prompt tokens, variation over the labelled queries, and sensitivity of the instability counts
(implements p56_p58_NOTA_2026-12-02.md; retrospective and descriptive).

Uses the files of a p49 configuration.  Every rule is fitted and evaluated on cuts 1 to 30, with the
fitting functions of p55.

Usage: READER=... python p56_p58_answer_checks.py hotpotqa|nq minilm6|bgem3
"""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0], "report"] + sys.argv[1:3]
import p49_rag_variants as v  # noqa: E402

base, N, CAP, DRAWS, NL, BOOT = v.base, v.N, v.CAP, 200, 10, 10000


def fit_threshold(D, G, cand=None):
    cand = np.unique(D) if cand is None else cand; k = np.maximum(np.stack([np.searchsorted(d, cand, side="right") for d in D]), 1); return cand[int(np.argmax(np.round(np.take_along_axis(G, k - 1, 1).mean(0), 12)))]


def cuts(D, t):
    return np.maximum((D <= t).sum(1), 1)


def main():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.ANSWERS))}; nq = len(P["queries"]); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S = np.stack([G[q["qid"]][1] for q in P["queries"]]); Y = np.stack([G[q["qid"]][2] for q in P["queries"]]); hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1)
    AF, EM, TK = np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1))
    for j, q in enumerate(P["queries"]):
        for m in range(CAP + 1):
            a = A[(q["qid"], m)]; AF[j, m] = max(base.answer_f1(a["answer"], x) for x in q["gold"]); EM[j, m] = any(base.norm(a["answer"]) == base.norm(x) for x in q["gold"]); TK[j, m] = a["tokens"]
    OBJ = {"passage F1": (2 * hits / (k + R))[:, :CAP], "passage F3": (10 * hits / (k + 9 * R))[:, :CAP], "answer": AF[:, 1:]}
    D = {"margin": (S[:, :1] - S)[:, :CAP], "range": ((S[:, :1] - S) / (S[:, :1] - S[:, -1:] + 1e-8))[:, :CAP]}; rows = np.arange(nq); idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq))
    q30 = np.quantile(D["margin"], (np.arange(30) + 0.5) / 30); names = [(r, o) for o in OBJ for r in ("fixed", "margin", "range")] + [("margin30", "answer")]
    f1 = {x: np.zeros(nq) for x in names}; tok = {x: np.zeros(nq) for x in names}; kk = {x: np.zeros(nq) for x in names}; cnt = np.zeros(nq); per = {x: [] for x in names}
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1; c = {}
        for o, g in OBJ.items():
            c[("fixed", o)] = np.full(nq, int(np.argmax(np.round(g[tr].mean(0), 12))) + 1)
            for r in D:
                c[(r, o)] = cuts(D[r], fit_threshold(D[r][tr], g[tr]))
        c[("margin30", "answer")] = cuts(D["margin"], fit_threshold(D["margin"][tr], OBJ["answer"][tr], q30))
        for x in names:
            f1[x][te] += AF[te, c[x][te]]; tok[x][te] += TK[te, c[x][te]]; kk[x][te] += c[x][te]; per[x].append(AF[te, c[x][te]].mean())
    print(f"{v.DATA}, {nq} queries, reader {v.READER}, re-ranker {v.RR}; {NL} labelled queries, {DRAWS} draws, cuts 1 to {CAP}")
    print("p56a and p57: rule, objective | answer F1, passages, tokens | fixed depth of closest tokens: k, tokens, answer F1, difference [95 % interval] | share of draws above the fixed depth fitted on the same objective | sd over draws")
    mt = TK[:, 1:].mean(0)
    for x in names:
        a, t = f1[x] / cnt, (tok[x] / cnt).mean(); m = int(np.abs(mt - t).argmin()) + 1; dd = a - AF[:, m]; b = dd[idx].mean(1); ref = ("fixed", x[1]); share = np.mean(np.array(per[x]) > np.array(per[ref])) if x[0] != "fixed" else float("nan")
        print(f"  {x[0]:8s} {x[1]:10s} | {a.mean():.4f} {(kk[x] / cnt).mean():5.2f} {t:5.0f} | k={m:2d} {mt[m - 1]:5.0f} {AF[:, m].mean():.4f} {dd.mean():+.4f} [{np.percentile(b, 2.5):+.4f}; {np.percentile(b, 97.5):+.4f}] | {share:.2f} | {np.std(per[x]):.4f}")
    print("p56b: threshold calibrated without labels on one half to the mean tokens of a fixed depth m, applied to the other half (mean, lowest, highest over five partitions)")
    for m in (2, 3, 5, 8, 10, 15):
        line = f"  m={m:2d}"
        for r in D:
            dif, reach, target = [], [], []
            for p in range(5):
                perm = np.random.RandomState(1000 + p).permutation(nq); a, b = perm[:500], perm[500:]; cand = np.unique(D[r][a]); kc = np.maximum(np.stack([np.searchsorted(dd, cand, side="right") for dd in D[r][a]]), 1); mean_tok = np.take_along_axis(TK[a, 1:], kc - 1, 1).mean(0)
                t = cand[int(np.abs(mean_tok - TK[a, m].mean()).argmin())]; c = cuts(D[r][b], t); dif.append(AF[b, c].mean() - AF[b, m].mean()); reach.append(TK[b, c].mean()); target.append(TK[b, m].mean())
            line += f" | {r}: tokens {np.mean(reach):5.0f} against {np.mean(target):5.0f}, answer F1 difference {np.mean(dif):+.4f} ({np.min(dif):+.4f}, {np.max(dif):+.4f})"
        print(line)
    print("p58: instability with other definitions of a correct answer (steps between depths 1 and 10; share of questions correct, wrong, correct again over depths 1 to 30)")
    for name, OK in [("exact match", EM[:, 1:] > 0)] + [(f"answer F1 >= {t}", AF[:, 1:] >= t) for t in (0.3, 0.5, 0.8)]:
        lost, gained, rel = (OK[:, :-1] & ~OK[:, 1:])[:, :9], (~OK[:, :-1] & OK[:, 1:])[:, :9], Y[:, 1:10] > 0; back = np.mean([any(OK[j, a] and not OK[j, a + 1] and OK[j, a + 2:].any() for a in range(CAP - 2)) for j in range(nq)])
        print(f"  {name:17s}: back and forth {back:.3f} | added passage labelled relevant: wrong to correct {gained[rel].mean():.4f}, correct to wrong {lost[rel].mean():.4f} | not labelled relevant: wrong to correct {gained[~rel].mean():.4f}, correct to wrong {lost[~rel].mean():.4f}")


if __name__ == "__main__":
    main()
