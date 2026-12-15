"""Report of the answer comparisons re-scored by the judge (the analysis fixed in p70_PREESPECIFICACION.md).

Reads the judgments written by `p70_llm_judge.py judge` and repeats the comparisons of p62 (Part 1) and of p64
(Part 2) with the judged correctness (0 or 1) in the place of answer F1.  Every comparison is printed twice, with
answer F1 and with the judgment, by the same code: the answer F1 lines must equal those of the stored reports of
p62 and p64, which is the reproduction gate of this script.  With the environment variable P70_GATE=1 the judgment
is replaced by exact match, so that the second column of Part 1 can be compared with the exact match lines of the
report of p62 before any judgment exists.

Stages:
  part1       margin(8) - fixed 8 and margin(8) - token prefix(8), both Qwen readers, 6 285 new questions
  part2       margin fitted on passage F1 - fixed depth of ten, and margin fitted on passage F3 - margin fitted on
              passage F1, both Qwen readers, with the draws and the fitting of p64
  validation  agreement of the judge with the labels of an author on the validation files

Usage: python p70b_judge_report.py part1 bgem3|minilm6
       python p70b_judge_report.py part2 hotpotqa|nq bgem3|minilm6
       python p70b_judge_report.py validation
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; STAGE, ARGS = sys.argv[1], sys.argv[2:]; os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; GATE = os.environ.get("P70_GATE") == "1"
READERS = (("qwen7b", "p62_frozen.json"), ("qwen14b", "p64_frozen.json")); LOG = Path.home() / "replica_cohen" / "judge" / "judgments_phi4.jsonl"


def judgments():
    """Judged correctness of every graded (set of questions, question id, answer) triple, and the replies that are neither word."""
    J, other = {}, 0
    for r in map(json.loads, open(LOG)):
        t = r["reply"].lower(); J[(r["set"], r["qid"], r["answer"])] = float(t.startswith("correct")); other += not (t.startswith("correct") or t.startswith("incorrect"))
    return J, other


def test(d, idx, boot):
    b = d[idx].mean(1); return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), max(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())), 1 / boot)


def pair(names, D, idx, boot, label):
    """Prints two paired tests with the Holm correction over the two."""
    ts = [test(d, idx, boot) for d in D]; lo = min(1.0, 2 * min(t[3] for t in ts)); hi = max(lo, max(t[3] for t in ts))
    for name, (o, a, z, p) in zip(names, ts):
        print(f"  {label:10s} {name}: {o:+.4f} [{a:+.4f}; {z:+.4f}], p={p:.4f}, Holm p={lo if p == min(t[3] for t in ts) else hi:.4f}")


def part1(rr):
    sys.argv = [sys.argv[0], "report", rr]
    import p62_confirmation as m
    base = m.base; P = json.load(open(m.W / "plan.json"))["queries"]; J, other = ({}, 0) if GATE else judgments()
    print(f"Part 1, hotpotqa (6 285 new questions), re-ranker {rr}; judgment = {'exact match (gate run)' if GATE else 'Phi-4 as judge'}" + ("" if GATE else f"; {len(J)} judged triples, {other} replies that are neither correct nor incorrect (counted 0)"))
    for tag, frozen in READERS:
        fr = json.load(open(HERE / frozen))[f"{rr}/{tag}"]; TK = json.load(open(m.W / f"tokens_{tag}.json")); A = {(x["qid"], x["k"]): x["answer"] for x in map(json.loads, open(m.W / f"answers_{tag}.jsonl"))}; F, C, E = {}, {}, {}
        for p in ("fixed 8", "margin(8)", "prefix(8)"):
            ans = [A[(q["qid"], m.policies(q["dist"], TK[q["qid"]], fr)[p])] for q in P]
            F[p] = np.array([max(base.answer_f1(a, x) for x in q["gold"]) for q, a in zip(P, ans)]); E[p] = np.array([float(any(base.norm(a) == base.norm(x) for x in q["gold"])) for q, a in zip(P, ans)])
            C[p] = E[p] if GATE else np.array([J[("hotpotqa-new", q["qid"], a)] for q, a in zip(P, ans)])
        n = len(P); idx = np.random.RandomState(0).randint(0, n, (m.BOOT, n)); names = ["margin(8) - fixed 8", "margin(8) - prefix(8)"]
        print(f"reader {tag}, {n} questions\n  {'policy':12s} {'answer F1':>10s} {'exact':>7s} {'judged':>7s} {'judge and exact match disagree':>32s}")
        for p in F:
            print(f"  {p:12s} {F[p].mean():10.4f} {E[p].mean():7.4f} {C[p].mean():7.4f} {(C[p] != E[p]).mean():32.4f}")
        pair(names, [F["margin(8)"] - F["fixed 8"], F["margin(8)"] - F["prefix(8)"]], idx, m.BOOT, "answer F1"); pair(names, [C["margin(8)"] - C["fixed 8"], C["margin(8)"] - C["prefix(8)"]], idx, m.BOOT, "judged")


def part2(data, rr):
    sys.argv = [sys.argv[0], "report", data, rr]
    import pandas as pd
    import p49_rag_variants as v
    import p34_rag_answers as base
    N, CAP, BOOT, DRAWS, NL = v.N, v.CAP, v.BOOT, 200, 10; P = json.load(open(v.W / "plan.json"))["queries"]; nq = len(P); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str})); J, other = ({}, 0) if GATE else judgments()
    S, Y = np.stack([G[q["qid"]][1] for q in P]), np.stack([G[q["qid"]][2] for q in P]); hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1); FB = {b: (1 + b * b) * hits / (k + b * b * R) for b in (1, 3)}; V = S - S[:, :1]
    cuts = [(np.random.RandomState(d).permutation(nq), d) for d in range(DRAWS)]; idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq)); names = ["margin (F1) - k=10", "margin (F3) - margin (F1)"]
    print(f"Part 2, {data}, re-ranker {rr}, {nq} queries, 10 labelled queries, 200 draws; judgment = {'exact match (gate run)' if GATE else 'Phi-4 as judge'}")
    for tag, _ in READERS:
        A = {(x["qid"], x["k"]): x["answer"] for x in map(json.loads, open(v.W / f"answers_{tag}.jsonl"))}
        AF = np.array([[max(base.answer_f1(A[(q["qid"], m)], x) for x in q["gold"]) for m in range(CAP + 1)] for q in P]); EM = np.array([[float(any(base.norm(A[(q["qid"], m)]) == base.norm(x) for x in q["gold"])) for m in range(CAP + 1)] for q in P])
        JC = EM if GATE else np.array([[J[(data, q["qid"], A[(q["qid"], m)])] for m in range(CAP + 1)] for q in P]); print(f"reader {tag}; over the 31 depths the judge and exact match disagree on a share {(JC != EM).mean():.4f} of the answers; judged correct {JC.mean():.4f}, exact match {EM.mean():.4f}; at ten passages judged {JC[:, 10].mean():.4f}, answer F1 {AF[:, 10].mean():.4f}")
        for label, X in (("answer F1", AF), ("judged", JC)):
            M = {b: np.zeros(nq) for b in FB}; cnt = np.zeros(nq)
            for perm, d in cuts:
                tr, te = perm[:NL], perm[NL:]; cnt[te] += 1
                for b in FB:
                    c = v.cut(V, base.fit(V[tr], FB[b][tr])); M[b][te] += X[te, c[te]]
            pair(names, [M[1] / cnt - X[:, 10], M[3] / cnt - M[1] / cnt], idx, BOOT, label)


def validation():
    """Agreement of the judge with the author on the random file (the estimate) and on the file of disagreements (a diagnostic)."""
    J, _ = judgments(); D = LOG.parent
    for name, role in (("validation_random_200", "estimate of the agreement"), ("validation_disagreements_100", "diagnostic of the hard cases, not an estimate")):
        if not (D / f"{name}.csv").exists():
            print(f"{name}: file not written"); continue
        key = {r["id"]: r for r in json.load(open(D / f"{name}_key.json"))}; rows = list(csv.DictReader(open(D / f"{name}.csv"))); lab = {int(r["id"]): r["label (correct / incorrect)"].strip().lower() for r in rows}
        done = {i: x for i, x in lab.items() if x in ("correct", "incorrect")}
        if len(done) < len(rows):
            print(f"{name}: {len(done)} of {len(rows)} triples labelled by the author; not reported until all are labelled"); continue
        a = np.array([float(done[i] == "correct") for i in sorted(done)]); j = np.array([J[("hotpotqa-new", key[i]["qid"], key[i]["answer"])] for i in sorted(done)]); n = len(a); po = (a == j).mean(); pe = a.mean() * j.mean() + (1 - a.mean()) * (1 - j.mean())
        z = 1.959964; c = (po + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(po * (1 - po) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        print(f"{name} ({role}): {n} triples, agreement {po:.4f} [{c - h:.4f}; {c + h:.4f}] (Wilson 95 % interval), Cohen's kappa {(po - pe) / (1 - pe):.4f}; author correct {a.mean():.4f}, judge correct {j.mean():.4f}")
        if name == "validation_random_200":
            print("  rule of the pre-specification: " + ("agreement of at least 0.90, the judged comparisons are reported" if po >= 0.90 else "agreement below 0.90, the judged comparisons are reported as unreliable and support no statement"))


if __name__ == "__main__":
    {"part1": lambda: part1(ARGS[0]), "part2": lambda: part2(ARGS[0], ARGS[1]), "validation": validation}[STAGE]()
