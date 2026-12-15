"""Prepare the items for the LLM-labelling experiment (exploratory).

For each collection, the 10 labelled queries of draw 0 of the few-label protocol (same draw as
``p22``/``p24``) and their 30 top passages by the BERT-L2 score (seed 1) are written, with the texts
and WITHOUT any human judgment, to ``~/replica_cohen/llm_labels/<collection>_items.json``.  A second
file ``<collection>_key.json`` keeps the human grades for the later comparison and must not be given
to the judge.  With ``--request`` it only writes the list of passages whose text is needed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.argv = [sys.argv[0], "--scores", "l2"] + sys.argv[1:]
H = Path.home() / "replica_cohen"; OUT = H / "llm_labels"; TOP, NLAB = 30, 10
SETS = ["dl19", "dl20", "trec-covid", "fiqa", "nq", "dbpedia-entity"]
QDL = {"dl19": (H / "bc-rag-app/results/ecir/trecdl19/trecdl19_qrels.csv", H / "bc-rag-app/results/ecir/trecdl19/bm25_pool/dl19_queries.json", H / "extras/bert-l2_dl19_B_head-only_Cohen_detD_candidates.csv", 2),
       "dl20": (H / "bc-rag-app/results/ecir/trecdl20/bm25_pool/dl20_qrels.csv", H / "bc-rag-app/results/ecir/trecdl20/bm25_pool/dl20_queries.json", H / "extras/bert-l2_dl20_B_head-only_Cohen_detD_candidates.csv", 2)}


def files(name):
    if name in QDL:
        return QDL[name]
    root = H / ("ood" if name in ("trec-covid", "fiqa", "dbpedia-entity") else "ood2")
    return root / "pools" / name / "qrels.csv", root / "pools" / name / "queries.json", root / "out" / f"{name}_s1_candidates.csv", 1


req = {}
for name in SETS:
    _, qf, cf, rel = files(name); cand = pd.read_csv(cf, dtype={"query_id": str, "doc_name": str}); kept = []
    for q, g in cand.groupby("query_id", sort=False):
        if (g["rel"] >= rel).sum() > 0:
            kept.append((q, g))
    perm = np.random.RandomState(0).permutation(len(kept))[:NLAB]; queries = json.load(open(qf)); items, key = [], []
    for j in perm:
        q, g = kept[j]; det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))[:TOP]
        for r, i in enumerate(o):
            items.append({"item": len(items), "query_id": q, "query": queries[str(q)], "pid": g["doc_name"].iloc[i]})
            key.append({"item": len(key), "query_id": q, "position": r + 1, "pid": g["doc_name"].iloc[i], "human_rel": int(g["rel"].iloc[i] >= rel)})
    req[name] = items; json.dump(key, open(OUT / f"{name}_key.json", "w"))
if "--request" in sys.argv:
    json.dump({n: sorted({(x["query_id"], x["pid"]) for x in v}) for n, v in req.items()}, open(OUT / "request.json", "w")); print({n: len(v) for n, v in req.items()}); raise SystemExit
texts = json.load(open(OUT / "texts.json"))
for name, items in req.items():
    for x in items:
        x["passage"] = texts[name][f"{x['query_id']}\t{x['pid']}"]; del x["pid"]
    json.dump(items, open(OUT / f"{name}_items.json", "w"), indent=1, ensure_ascii=False)
    print(name, len(items), "items,", sum(len(x["passage"].split()) for x in items), "words")
