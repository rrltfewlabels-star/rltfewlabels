"""Sensitivity of the confirmation of p62 and p64 to the system message (implements p69_PREESPECIFICACION.md).

Generates, for the 6 285 new HotpotQA questions and bge-reranker-v2-m3, the answers of the policies of p62 at the
cuts of p62 under another system message, with the 7B or the 14B reader.  The generation and report functions of
p62_confirmation.py are called without modification; this script points their module variables to the reader, to
the system message and to files of their own.  The cuts are kept by giving the functions the prompt lengths of the
original message.

Stages:
  freeze    writes p69_frozen.json, the entries of p62_frozen.json under the names used here
  generate  resumable
  report    gates, the report of p62, the share of yes/no answers and the change against the original message

Usage: python p69_prompt_sensitivity.py freeze
       python p69_prompt_sensitivity.py generate|report 7b|14b b|c
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; READERS = {"7b": "Qwen/Qwen2.5-7B-Instruct", "14b": "Qwen/Qwen2.5-14B-Instruct"}; ORIGINAL = {"7b": "p62_frozen.json", "14b": "p64_frozen.json"}
MESSAGES = {"b": "You answer questions using the passages provided. Reply with the short answer only. Do not explain.",
            "c": "You answer questions using the passages provided. Reply with the short answer only. If the passages do not contain the answer, reply with your best guess. Do not explain."}
os.environ["READER"] = READERS["7b"]; STAGE, ARGS = sys.argv[1], sys.argv[2:]


def yes_no(a):
    return a.strip().lower().rstrip(".") in ("yes", "no")


def freeze():
    old = json.load(open(HERE / "p62_frozen.json"))["bgem3/qwen7b"]; json.dump({f"bgem3/qwen{r}_p{m}": old for r in READERS for m in MESSAGES}, open(HERE / "p69_frozen.json", "w"), indent=1, sort_keys=True); print("p69_frozen.json written")


def main(stage, r, msg):
    sys.argv = [sys.argv[0], "report", "bgem3"]
    import p62_confirmation as m
    tag, old = f"qwen{r}_p{msg}", f"qwen{r}"; m.v.SHORT[READERS[r]] = tag; m.v.READER = READERS[r]; m.SHORT = tag; m.ANSWERS = m.W / f"answers_{tag}.jsonl"; m.TOKENS = m.W / f"tokens_{tag}.json"; m.FROZEN = HERE / "p69_frozen.json"
    if stage == "generate":
        if not m.TOKENS.exists():
            shutil.copy(m.W / "tokens_qwen7b.json", m.TOKENS)
        m.base.SYSTEM = MESSAGES[msg]; return m.generate()
    new = {(x["qid"], x["k"]): x for x in map(json.loads, open(m.ANSWERS))}; ref = {(x["qid"], x["k"]): x for x in map(json.loads, open(m.W / f"answers_{old}.jsonl"))}; shift = {new[p]["tokens"] - ref[p]["tokens"] for p in new if p in ref}
    print(f"gates {tag}: {len(new)} answers; same (question, depth) pairs as the original run: {set(new) == set(ref)}; prompt tokens minus those of the original message: {sorted(shift)}")
    m.report(); R, _ = m.load("bgem3"); P = json.load(open(m.W / "plan.json"))["queries"]; fr = json.load(open(m.FROZEN))[f"bgem3/{tag}"]; TK = json.load(open(m.TOKENS)); n = len(R["fixed 8"])
    cuts = [m.policies(q["dist"], TK[q["qid"]], fr) for q in P[:n]]
    print("  answers that are exactly yes or no: " + ", ".join(f"{p} {np.mean([yes_no(new[(q['qid'], c[p])]['answer']) for q, c in zip(P, cuts)]):.3f}" for p in ("fixed 8", "margin(8)", "prefix(8)")) + f"; references {np.mean([any(yes_no(g) for g in q['gold']) for q in P[:n]]):.3f}")
    m.SHORT, m.FROZEN = old, HERE / ORIGINAL[r]; R0, _ = m.load("bgem3"); assert len(R0["fixed 8"]) == n
    d = (R["margin(8)"][:, 0] - R["fixed 8"][:, 0]) - (R0["margin(8)"][:, 0] - R0["fixed 8"][:, 0]); b = d[np.random.RandomState(0).randint(0, n, (m.BOOT, n))].mean(1)
    print(f"  effect of the message, (margin(8) - fixed 8) with message {msg.upper()} minus the same with the original message, {n} questions: {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}; {np.percentile(b, 97.5):+.4f}]")
    print(f"  mean answer F1 of fixed 8: original message {R0['fixed 8'][:, 0].mean():.4f}, message {msg.upper()} {R['fixed 8'][:, 0].mean():.4f}")


if __name__ == "__main__":
    freeze() if STAGE == "freeze" else main(STAGE, ARGS[0], ARGS[1])
