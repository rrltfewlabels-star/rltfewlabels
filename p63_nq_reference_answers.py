"""Count of the Natural Questions queries left for a confirmation that have accepted answers.

p40_rag_nq.py matches the BEIR NQ queries with the validation split of NQ-open by normalised question text
and evaluates on the first 1,000 matched queries of a fixed permutation.  This script repeats that matching
and counts, among the queries that remain, how many have a list of accepted answers.  It is the source of the
sentence in the limitations that explains why Natural Questions was left out of the confirmation (p62).

Usage: python p63_nq_reference_answers.py > out/p63_nq_reference_answers.txt
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import p34_rag_answers as base

H = base.H; CAND = H / "ood2" / "out_minilm6" / "nq_s1_candidates.csv"; POOL = H / "ood2" / "pools" / "nq"; NQ = 1000

if __name__ == "__main__":
    gold_file = next((Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub").glob("datasets--google-research-datasets--nq_open/snapshots/*/nq_open/validation-*.parquet"))
    G = pd.read_parquet(gold_file); gold = {base.norm(q) for q in G["question"]}; queries = json.load(open(POOL / "queries.json"))
    cand = pd.read_csv(CAND, dtype={"query_id": str, "doc_name": str}, usecols=["query_id", "rel"]); qid = [q for q, g in cand.groupby("query_id", sort=False) if (g["rel"] >= 1).any()]
    has = np.array([base.norm(queries[q]) in gold for q in qid]); n = len(qid); order = np.random.RandomState(0).permutation(n)
    ev = [i for i in order if has[i]][:NQ]; rest = [i for i in order if i not in set(ev)]
    stored = [q["qid"] for q in json.load(open(H / "rag_nq" / "plan_nq.json"))["queries"]]
    print(f"queries with a relevant candidate: {n}")
    print(f"with accepted answers in NQ-open (validation): {int(has.sum())}")
    print(f"evaluation queries of p40: {len(ev)}; identical to the stored plan: {[qid[i] for i in ev] == stored}")
    print(f"remaining queries: {len(rest)}; with accepted answers: {int(has[rest].sum())}")
