"""How often the answer of the reader changes when one more passage is added (descriptive, not pre-specified).

Uses the answers of a p49 configuration for every number of passages, 1 to 30.  An answer counts as
correct when its answer F1 is at least 0.5.  Reported per configuration: transitions between k and
k + 1 that turn a correct answer into a wrong one and the reverse, split by whether the added passage
is labelled relevant, and the share of questions whose correctness changes more than once.

Usage: READER=... python p54_answer_instability.py hotpotqa|nq minilm6|bgem3
"""
import json
import sys

import numpy as np
import pandas as pd

sys.argv = [sys.argv[0], "report"] + sys.argv[1:3]
import p49_rag_variants as v  # noqa: E402

base, CAP = v.base, v.CAP


def main():
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(v.ANSWERS))}; G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str})); nq = len(P["queries"])
    OK = np.array([[max(base.answer_f1(A[(q["qid"], k)], x) for x in q["gold"]) >= 0.5 for k in range(1, CAP + 1)] for q in P["queries"]])
    TXT = [[base.norm(A[(q["qid"], k)]) for k in range(1, CAP + 1)] for q in P["queries"]]; Y = np.stack([G[q["qid"]][2][:CAP] for q in P["queries"]]).astype(bool)
    lost, gained, added = OK[:, :-1] & ~OK[:, 1:], ~OK[:, :-1] & OK[:, 1:], Y[:, 1:]; flips = (lost | gained).sum(1); changed = np.array([[a != b for a, b in zip(t[:-1], t[1:])] for t in TXT])
    print(f"{v.DATA}, {nq} queries, reader {v.READER}, re-ranker {v.RR}; correct = answer F1 >= 0.5; depths 1 to {CAP}")
    print(f"  correct at k=1 {OK[:, 0].mean():.3f}, k=10 {OK[:, 9].mean():.3f}, k=30 {OK[:, -1].mean():.3f}; correct at every depth {OK.all(1).mean():.3f}, at none {(~OK).all(1).mean():.3f}, at some but not all {(OK.any(1) & ~OK.all(1)).mean():.3f}")
    for lo, hi in ((1, 10), (10, 30)):
        s = slice(lo - 1, hi - 1); n = nq * (hi - lo); r, i = added[:, s], ~added[:, s]
        print(f"  adding one passage, depths {lo} to {hi}: text of the answer changes in {changed[:, s].mean():.3f} of the steps; correct -> wrong {lost[:, s].sum()} ({lost[:, s].sum() / n:.4f}), wrong -> correct {gained[:, s].sum()} ({gained[:, s].sum() / n:.4f})")
        print(f"    added passage labelled relevant ({r.sum()} steps): correct -> wrong {lost[:, s][r].mean():.4f}, wrong -> correct {gained[:, s][r].mean():.4f}; not relevant ({i.sum()} steps): correct -> wrong {lost[:, s][i].mean():.4f}, wrong -> correct {gained[:, s][i].mean():.4f}")
    print(f"  questions by number of changes of correctness over the {CAP - 1} steps: 0: {(flips == 0).mean():.3f}, 1: {(flips == 1).mean():.3f}, 2: {(flips == 2).mean():.3f}, 3 or more: {(flips >= 3).mean():.3f}; correct, then wrong, then correct again at some point: {np.mean([any(OK[j, a] and not OK[j, b] and OK[j, b + 1:].any() for a in range(CAP - 2) for b in (a + 1,)) for j in range(nq)]):.3f}")


if __name__ == "__main__":
    main()
