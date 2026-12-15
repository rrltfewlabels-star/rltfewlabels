"""Answer F1 by the number of relevant passages delivered (HotpotQA, descriptive).

Every HotpotQA question has two supporting passages.  For each reader, the answers generated in p34
to p36 are grouped by how many of the judged relevant passages were among those delivered, pooling
the cuts of all the rules, and the mean answer F1 of each group is reported.

Usage: python p46_answer_by_support.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for rag_dir, reader in (("rag", "Qwen/Qwen2.5-1.5B-Instruct"), ("rag7b", "Qwen/Qwen2.5-7B-Instruct")):
    os.environ["RAG_DIR"] = rag_dir; sys.argv = sys.argv[:1]; sys.modules.pop("p34_rag_answers", None)
    import p34_rag_answers as base
    W = base.W; P = json.load(open(W / "plan.json")); P35 = json.load(open(W / "plan35.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(W / "answers.jsonl"))}
    gold = pd.read_parquet(next((Path.home() / ".cache" / "huggingface" / "hub").glob("datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")), columns=["id", "answer"]).set_index("id")["answer"]
    rows = set()
    for j, q in enumerate(P["queries"]):
        ks = {min(int(k), base.CAP) for k in q["cuts"].values()} | {min(int(c[j]), base.CAP) for c in P35["cuts"].values()}
        for k in ks:
            if (q["qid"], k) in A:
                rows.add((q["qid"], k, sum(r <= k for r in P35["rel_ranks"][j]), len(P35["rel_ranks"][j]), base.answer_f1(A[(q["qid"], k)]["answer"], gold[q["orig"]])))
    D = pd.DataFrame(sorted(rows), columns=["qid", "k", "delivered", "relevant", "f1"])
    print(f"\nreader {reader}: {len(D)} distinct (query, cut) pairs; relevant passages among the candidates per query: {D.drop_duplicates('qid').relevant.value_counts().sort_index().to_dict()}")
    print(D.groupby("delivered").f1.agg(["mean", "size"]).round(3).to_string())
    two = D[D.relevant == 2]; print("queries with two relevant candidates only:\n" + two.groupby("delivered").f1.agg(["mean", "size"]).round(3).to_string())
