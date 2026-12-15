"""The confirmation of p62 with Phi-4 as the reader (implements p71_PREESPECIFICACION.md).

The generation and report functions of p62_confirmation.py are called without modification; this script points
their module variables to the reader and to files of its own.  The cuts of every policy are those of p62: the
functions receive the prompt lengths of the Qwen tokenizer, copied from the files of p62.

Stages:
  freeze    writes p71_frozen.json, the entries of p62_frozen.json under the name of this reader
  generate  resumable
  report    gate, the report of p62, the share of yes/no answers and the contrast with the 7B reader

Usage: python p71_third_reader.py freeze
       python p71_third_reader.py generate|report bgem3|minilm6
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; READER, TAG = "microsoft/phi-4", "phi4"; os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; STAGE, ARGS = sys.argv[1], sys.argv[2:]


def yes_no(a):
    return a.strip().lower().rstrip(".") in ("yes", "no")


def freeze():
    old = json.load(open(HERE / "p62_frozen.json")); json.dump({k.replace("qwen7b", TAG): x for k, x in old.items()}, open(HERE / "p71_frozen.json", "w"), indent=1, sort_keys=True); print("p71_frozen.json written")


def main(stage, rr):
    sys.argv = [sys.argv[0], "report", rr]
    import p62_confirmation as m
    m.v.SHORT[READER] = TAG; m.v.READER = READER; m.SHORT = TAG; m.ANSWERS = m.W / f"answers_{TAG}.jsonl"; m.TOKENS = m.W / f"tokens_{TAG}.json"; m.FROZEN = HERE / "p71_frozen.json"
    if stage == "generate":
        if not m.TOKENS.exists():
            shutil.copy(m.W / "tokens_qwen7b.json", m.TOKENS)
        return m.generate()
    new = {(x["qid"], x["k"]): x for x in map(json.loads, open(m.ANSWERS))}; ref = {(x["qid"], x["k"]) for x in map(json.loads, open(m.W / "answers_qwen7b.jsonl"))}
    print(f"gate {rr}/{TAG}: {len(new)} answers; same (question, depth) pairs as p62: {set(new) == ref}; empty answers {sum(not x['answer'] for x in new.values())}")
    m.report(); R, _ = m.load(rr); P = json.load(open(m.W / "plan.json"))["queries"]; fr = json.load(open(m.FROZEN))[f"{rr}/{TAG}"]; TK = json.load(open(m.TOKENS)); n = len(R["fixed 8"]); cuts = [m.policies(q["dist"], TK[q["qid"]], fr) for q in P[:n]]
    print("  answers that are exactly yes or no: " + ", ".join(f"{p} {np.mean([yes_no(new[(q['qid'], c[p])]['answer']) for q, c in zip(P, cuts)]):.3f}" for p in ("fixed 8", "margin(8)", "prefix(8)")) + f"; references {np.mean([any(yes_no(g) for g in q['gold']) for q in P[:n]]):.3f}")
    m.SHORT, m.FROZEN = "qwen7b", HERE / "p62_frozen.json"; R7, _ = m.load(rr); k = min(n, len(R7["fixed 8"]))
    d = (R["margin(8)"][:k, 0] - R["fixed 8"][:k, 0]) - (R7["margin(8)"][:k, 0] - R7["fixed 8"][:k, 0]); b = d[np.random.RandomState(0).randint(0, k, (m.BOOT, k))].mean(1)
    print(f"  effect of the reader, (margin(8) - fixed 8) with {TAG} minus the same with qwen7b, {k} questions: {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}; {np.percentile(b, 97.5):+.4f}]")


if __name__ == "__main__":
    freeze() if STAGE == "freeze" else main(STAGE, ARGS[0])
