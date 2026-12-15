"""Checks added to p64 by its addendum of 10 Dec 2026 (p64_ADENDA_2026-12-10.md).

  common-range <collection> <re-ranker>   the report of p55_objective_rule_labels.py, run without modification on
                                           the answers of the 14B reader (rules fitted and evaluated on cuts 1 to 30)
  pairing                                  the two samples of the contrast between readers in Part 1 hold the same
                                           question identifiers in the same order

Usage: python p64b_addendum_checks.py common-range hotpotqa|nq bgem3|minilm6
       python p64b_addendum_checks.py pairing
"""
import json
import os
import sys
from pathlib import Path

READER, TAG = "Qwen/Qwen2.5-14B-Instruct", "qwen14b"; os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; STAGE, ARGS = sys.argv[1], sys.argv[2:]

if STAGE == "common-range":
    sys.argv = [sys.argv[0], "report", ARGS[0], ARGS[1]]
    import p49_rag_variants as v
    v.SHORT[READER] = TAG; v.READER = READER; v.ANSWERS = v.W / f"answers_{TAG}.jsonl"; sys.argv = [sys.argv[0], ARGS[0], ARGS[1]]
    import p55_objective_rule_labels as f
    f.main()
else:
    H = Path.home() / "replica_cohen" / "p62"
    for rr in ("bgem3", "minilm6"):
        P = [q["qid"] for q in json.load(open(H / f"hotpotqa__{rr}" / "plan.json"))["queries"]]; seen = {}
        for tag in ("qwen7b", TAG):
            have = {}
            for r in map(json.loads, open(H / f"hotpotqa__{rr}" / f"answers_{tag}.jsonl")):
                have.setdefault(r["qid"], set()).add(r["k"])
            seen[tag] = have
        same = sum(seen["qwen7b"].get(q) == seen[TAG].get(q) for q in P)
        print(f"pairing {rr}: {len(P)} questions in the plan, in one order for both readers; the set of depths answered is the same for both readers in {same} of {len(P)}; questions missing for a reader: {sum(q not in seen['qwen7b'] for q in P)} (7B), {sum(q not in seen[TAG] for q in P)} (14B)")
