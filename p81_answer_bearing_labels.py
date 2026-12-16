"""Margin rule fitted on passage F1 when the passages that contain the answer also count as relevant
(implements p81_NOTA_2026-12-16.md; exploratory).

Three labelings of the 200 candidates of each question are compared: the labels of the collection
(``original``), the passages whose text contains a reference answer (``answer``) and their union
(``union``).  For each one the margin rule is fitted on passage F1 with ten labeled questions, as in
p76, and the stored answers of the readers are looked up at its cuts.  No reader is run.

The first block is a gate: with the original labels and all the questions the script recomputes two
points of p76 and stops if they differ from the stored values.

Usage: python p81_answer_bearing_labels.py hotpotqa|nq minilm6|bgem3
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; sys.argv = [sys.argv[0], "report", sys.argv[1], sys.argv[2]]
import p34_rag_answers as base  # noqa: E402
import p49_rag_variants as v  # noqa: E402

N, CAP, BOOT, DRAWS, NL = v.N, v.CAP, v.BOOT, 200, 10
OUT = Path(__file__).resolve().parent / "out"
POOL = base.H / "ood2" / "pools_text" / v.DATA / "pool_top200.jsonl"
UNMATCHABLE = ("yes", "no", "noanswer", "")


def fitted(V, G, AF, TK):
    """Per-question answer F1, tokens and passages of a threshold on V fitted on G with ten questions, averaged over the draws."""
    nq = len(V); a, t, k, cnt = (np.zeros(nq) for _ in range(4))
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]
        c = v.cut(V, base.fit(V[tr], G[tr]))[te]
        a[te] += AF[te, c]; t[te] += TK[te, c]; k[te] += c; cnt[te] += 1
    return a / cnt, t / cnt, k / cnt


def passage_f1(Y):
    """Passage F1 of every cut 1..N for a 0/1 relevance matrix in ranked order."""
    return 2 * np.cumsum(Y, 1) / (np.arange(1, N + 1) + Y.sum(1, keepdims=True))


def answer_bearing(P, docs):
    """0/1 matrix, questions by ranked candidates: the passage text contains a reference answer as a sequence of words."""
    want = {(q["qid"], d): (i, j) for i, q in enumerate(P["queries"]) for j, d in enumerate(docs[i])}
    golds = [[" " + base.norm(g) + " " for g in q["gold"] if base.norm(g) not in UNMATCHABLE] for q in P["queries"]]
    A = np.zeros((len(P["queries"]), N)); seen = 0
    with open(POOL) as f:
        for line in f:
            r = json.loads(line); at = want.get((r["query_id"], r["pid"]))
            if at is not None:
                seen += 1; text = " " + base.norm(r["text"]) + " "
                A[at] = float(any(g in text for g in golds[at[0]]))
    assert seen == len(want), f"{len(want) - seen} candidate texts are missing from {POOL}"
    return A, np.array([len(g) > 0 for g in golds])


def interval(d, idx):
    boot = d[idx].mean(1); return f"{d.mean():+.4f} [{np.percentile(boot, 2.5):+.4f}; {np.percentile(boot, 97.5):+.4f}]"


def main():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); nq = len(P["queries"]); rows = np.arange(nq)
    G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    docs = [G[q["qid"]][0] for q in P["queries"]]
    S = np.stack([G[q["qid"]][1] for q in P["queries"]]); Y = np.stack([G[q["qid"]][2] for q in P["queries"]])
    assert all(list(d[:CAP]) == q["docs"] for d, q in zip(docs, P["queries"])), "ranked candidates differ from the passages given to the readers"
    M = S - S[:, :1]
    answers = {}
    for tag in ("qwen7b", "phi35"):
        A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.W / f"answers_{tag}.jsonl"))}
        AF = np.array([[max(base.answer_f1(A[(q["qid"], m)]["answer"], x) for x in q["gold"]) for m in range(CAP + 1)] for q in P["queries"]])
        TK = np.array([[A[(q["qid"], m)]["tokens"] for m in range(CAP + 1)] for q in P["queries"]], float)
        answers[tag] = (AF, TK)

    stored = json.load(open(OUT / f"p76_values_{v.DATA}_{v.RR}.json")); F = passage_f1(Y); oracle = F[:, :CAP].argmax(1) + 1
    print(f"gate: {v.DATA}, re-ranker {v.RR}, original labels, all {nq} questions, against out/p76_values_{v.DATA}_{v.RR}.json")
    for tag, (AF, TK) in answers.items():
        a, t, k = fitted(M, F, AF, TK)
        for name, got in (("margin (F1), 10 labels", (k.mean(), t.mean(), a.mean())), ("best cut of passage F1", (oracle.mean(), TK[rows, oracle].mean(), AF[rows, oracle].mean()))):
            ref = stored[tag]["points"][name]; want = (ref["passages"], ref["tokens"], ref["f1"]); same = np.allclose(got, want, rtol=0, atol=1e-12)
            print(f"  {tag} {name:24s} passages {got[0]:.4f} tokens {got[1]:.2f} answer F1 {got[2]:.6f} | stored {want[0]:.4f} {want[1]:.2f} {want[2]:.6f} | {'identical' if same else 'DIFFERENT'}")
            assert same, "the gate failed; the rows below would not be comparable with p76"

    B, ok = answer_bearing(P, docs); keep = np.flatnonzero(ok); n = len(keep); idx = np.random.RandomState(0).randint(0, n, (BOOT, n)); r = np.arange(n)
    labels = {"original": Y[keep], "answer": B[keep], "union": np.maximum(Y, B)[keep]}; Mk = M[keep]
    print(f"\n{v.DATA}, re-ranker {v.RR}: {n} of {nq} questions have a reference answer that can be matched in a passage ({nq - n} are yes or no)")
    lab, top = Y[keep] > 0, slice(0, CAP)
    print(f"passages labeled relevant by the collection that contain the answer: {100 * B[keep][lab].mean():.1f} % of {int(lab.sum())}")
    print(f"passages that contain the answer and are not labeled relevant, per question: {((B[keep] > 0) & ~lab).sum(1).mean():.2f} among the 200 candidates, {((B[keep] > 0) & ~lab)[:, top].sum(1).mean():.2f} among the first {CAP}")
    for name, L in labels.items():
        print(f"  {name:9s} relevant per question among 200: {L.sum(1).mean():.2f}; questions with none: {int((L.sum(1) == 0).sum())}")
    for tag, (AF, TK) in answers.items():
        AF, TK = AF[keep], TK[keep]; curve_f, curve_t = AF[:, 1:].mean(0), TK[:, 1:].mean(0); res = {}
        print(f"\n{v.DATA}, re-ranker {v.RR}, reader {tag}, {n} questions; fixed depth 10: {curve_f[9]:.4f} at {curve_t[9]:.0f} tokens")
        print(f"{'point':34s} {'passages':>8s} {'tokens':>7s} {'answer F1':>9s} | minus fixed depth 10 [95 % interval] | nearest fixed depth: k, difference [95 % interval]")
        for name, L in labels.items():
            Fl = passage_f1(L); best = Fl[:, :CAP].argmax(1) + 1
            res[f"margin fitted on {name}"] = fitted(Mk, Fl, AF, TK); res[f"best cut of passage F1, {name}"] = (AF[r, best], TK[r, best], best.astype(float))
        for name, (a, t, k) in res.items():
            m = int(np.abs(curve_t - t.mean()).argmin()) + 1
            print(f"{name:34s} {k.mean():8.2f} {t.mean():7.0f} {a.mean():9.4f} | {interval(a - AF[:, 10], idx)} | {m:2d} {interval(a - AF[:, m], idx)}")
        for other in ("answer", "union"):
            print(f"margin fitted on {other} minus margin fitted on original, answer F1: {interval(res[f'margin fitted on {other}'][0] - res['margin fitted on original'][0], idx)}")


if __name__ == "__main__":
    main()
