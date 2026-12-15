"""Answer experiments of p62, p49 and p50 with a larger reader (implements p64_PREESPECIFICACION.md).

The generation and report functions of the earlier scripts are called without modification.  Those scripts look
up the reader in a table when they are imported, so this script imports them with the 7B reader in the
environment and then points their module variables (reader name, answer file, token file, frozen thresholds) to
the reader of this experiment.  The reader is Qwen2.5-14B-Instruct; the environment variable P64_READER=7b selects
the stored answers of the 7B reader instead, which is how the analysis gate is run.

Stages of Part 1 (6 285 new HotpotQA questions, policies and frozen numbers of p62):

  freeze            writes p64_frozen.json, the entries of p62_frozen.json under the name of this reader
  confirm-generate  prompt tokens of every depth and one answer per distinct cut; resumable
  confirm-gate      compares the stored prompt tokens of this reader with those of the 7B reader, all prompts
  confirm-report    the report of p62 and the difference between the effect with this reader and with the 7B reader

Stages of Part 2 (1 000 evaluation queries, every number of passages from 0 to 30):

  allk-gate         prompt tokens of 200 sampled (query, depth) pairs against those stored for the 7B reader
  allk-generate     the answers; resumable
  allk-report       the two primary tests, mean answer F1 by depth, and the reports of p49 and p50

Usage: python p64_larger_reader.py freeze
       python p64_larger_reader.py confirm-generate|confirm-gate|confirm-report bgem3|minilm6
       python p64_larger_reader.py allk-gate|allk-generate|allk-report hotpotqa|nq bgem3|minilm6
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; OLD_READER, OLD_TAG = "Qwen/Qwen2.5-7B-Instruct", "qwen7b"
NEW_READER, NEW_TAG = (OLD_READER, OLD_TAG) if os.environ.get("P64_READER") == "7b" else ("Qwen/Qwen2.5-14B-Instruct", "qwen14b")
FROZEN = HERE / ("p62_frozen.json" if NEW_TAG == OLD_TAG else "p64_frozen.json"); STAGE, ARGS = sys.argv[1], sys.argv[2:]
os.environ["READER"] = OLD_READER


def point(v):
    """Makes the module of p49 use the reader of this experiment."""
    v.SHORT[NEW_READER] = NEW_TAG; v.READER = NEW_READER; v.ANSWERS = v.W / f"answers_{NEW_TAG}.jsonl"


def freeze():
    old = json.load(open(HERE / "p62_frozen.json")); json.dump({k.replace(OLD_TAG, "qwen14b"): x for k, x in old.items()}, open(HERE / "p64_frozen.json", "w"), indent=1, sort_keys=True); print("p64_frozen.json written:", ", ".join(k.replace(OLD_TAG, "qwen14b") for k in old))


def confirm(stage, rr):
    sys.argv = [sys.argv[0], "report", rr]
    import p62_confirmation as m
    point(m.v); m.SHORT = NEW_TAG; m.ANSWERS = m.W / f"answers_{NEW_TAG}.jsonl"; m.TOKENS = m.W / f"tokens_{NEW_TAG}.json"; m.FROZEN = FROZEN
    if stage == "generate":
        return m.generate()
    if stage == "gate":
        new, old = json.load(open(m.TOKENS)), json.load(open(m.W / f"tokens_{OLD_TAG}.json")); same = sum(new[q] == old[q] for q in old if q in new)
        return print(f"token gate {rr}/{NEW_TAG}: prompt tokens of the 30 depths equal to those of the 7B reader in {same} of {len(old)} questions ({len(new)} computed)")
    m.report()
    if NEW_TAG != OLD_TAG and rr == "bgem3":
        R, _ = m.load(rr); m.SHORT, m.FROZEN = OLD_TAG, HERE / "p62_frozen.json"; R7, _ = m.load(rr); n = min(len(R["fixed 8"]), len(R7["fixed 8"]))
        d = (R["margin(8)"][:n, 0] - R["fixed 8"][:n, 0]) - (R7["margin(8)"][:n, 0] - R7["fixed 8"][:n, 0]); b = d[np.random.RandomState(0).randint(0, n, (m.BOOT, n))].mean(1)
        print(f"  effect of the reader, (margin(8) - fixed 8) with {NEW_TAG} minus the same with {OLD_TAG}, {n} questions: {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}; {np.percentile(b, 97.5):+.4f}]")


def primary(v, base):
    """The two primary tests of Part 2 and the mean answer F1 by depth, with the draws and the fitting of p50."""
    import pandas as pd
    N, CAP, BOOT, DRAWS, NL = v.N, v.CAP, v.BOOT, 200, 10; P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(v.ANSWERS))}; nq = len(P["queries"]); G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    S, Y = np.stack([G[q["qid"]][1] for q in P["queries"]]), np.stack([G[q["qid"]][2] for q in P["queries"]]); hits, R, k = np.cumsum(Y, 1), Y.sum(1, keepdims=True), np.arange(1, N + 1)
    FB = {b: (1 + b * b) * hits / (k + b * b * R) for b in (1, 3)}; AF = np.array([[max(base.answer_f1(A[(q["qid"], m)]["answer"], x) for x in q["gold"]) for m in range(CAP + 1)] for q in P["queries"]])
    V = S - S[:, :1]; M = {b: np.zeros(nq) for b in FB}; K = {b: np.zeros(nq) for b in FB}; cnt = np.zeros(nq)
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1
        for b in FB:
            c = v.cut(V, base.fit(V[tr], FB[b][tr])); M[b][te] += AF[te, c[te]]; K[b][te] += c[te]
    idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq)); tests = []
    for name, d in (("margin (F1) - k=10", M[1] / cnt - AF[:, 10]), ("margin (F3) - margin (F1)", M[3] / cnt - M[1] / cnt)):
        boot = d[idx].mean(1); tests.append((name, d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)))
    lo = min(1.0, 2 * min(t[4] for t in tests)); hi = max(lo, max(t[4] for t in tests)); means = AF.mean(0)
    print(f"{v.DATA}, re-ranker {v.RR}, reader {v.READER}, {nq} queries, 10 labelled queries, 200 draws\nprimary tests of p64, mean difference in answer F1 [95 % bootstrap interval], p, Holm p over the two")
    for name, o, a, z, p in tests:
        print(f"  {name}: {o:+.4f} [{a:+.4f}; {z:+.4f}], p={p:.4f}, Holm p={lo if p == min(t[4] for t in tests) else hi:.4f}")
    print(f"  mean passages: margin (F1) {(K[1] / cnt).mean():.2f}, margin (F3) {(K[3] / cnt).mean():.2f}\nmean answer F1 by fixed depth (highest at {int(means.argmax())} passages):\n  " + "  ".join(f"{m}:{means[m]:.4f}" for m in range(CAP + 1)) + "\n")


def allk(stage, data, rr):
    sys.argv = [sys.argv[0], "report", data, rr]
    import p49_rag_variants as v
    import p34_rag_answers as base
    stored = v.ANSWERS; point(v)
    if stage == "generate":
        return v.generate()
    if stage == "gate":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(NEW_READER); P = json.load(open(v.W / "plan.json")); T = json.load(open(v.W / "texts.json")); A = {(r["qid"], r["k"]): r["tokens"] for r in map(json.loads, open(stored))}; rs = np.random.RandomState(0)
        pairs = [(P["queries"][int(rs.randint(len(P["queries"])))], int(rs.randint(0, v.CAP + 1))) for _ in range(200)]
        same = sum(len(tok(tok.apply_chat_template([{"role": "system", "content": base.SYSTEM}, {"role": "user", "content": v.build(q, k, T)}], tokenize=False, add_generation_prompt=True))["input_ids"]) == A[(q["qid"], k)] for q, k in pairs)
        return print(f"token gate {data}/{rr}/{NEW_TAG}: prompt tokens equal to those stored for the 7B reader in {same} of {len(pairs)} sampled pairs")
    primary(v, base)
    if "--primary" not in ARGS:
        v.report(); print()
        import p50_fbeta_fit as f
        f.main()


if __name__ == "__main__":
    if STAGE == "freeze":
        freeze()
    elif STAGE.startswith("confirm-"):
        confirm(STAGE.split("-")[1], ARGS[0])
    else:
        allk(STAGE.split("-")[1], ARGS[0], ARGS[1])
