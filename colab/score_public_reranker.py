"""Score BM25 pools with a public cross-encoder re-ranker from the Hugging Face Hub.

Reads the pools written by ``beir_pools.py`` (or the TREC DL pools of the original artifact, which
have the same line format) and writes one candidate file per collection with the same columns as
``p14_out_of_domain.py``, so the truncation analyses run unchanged on any re-ranker.  The score is
the single logit of the sequence-classification head; nothing is trained.

Usage: python score_public_reranker.py --model cross-encoder/ms-marco-MiniLM-L-6-v2 --tag minilm6 \
           --pool <pool.jsonl> --queries <queries.json> --qrels <qrels.csv> --out <dir> --name <collection>
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--pool", required=True); ap.add_argument("--queries", required=True); ap.add_argument("--qrels", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--max-length", type=int, default=512)
A = ap.parse_args()
out = Path(A.out); out.mkdir(parents=True, exist_ok=True); target = out / f"{A.name}_s1_candidates.csv"
if target.exists():
    raise SystemExit(f"already scored: {target}")
queries = {str(k): v for k, v in json.load(open(A.queries)).items()}
qr = pd.read_csv(A.qrels, dtype={"query_id": str, "doc_name": str}); qrels = {}
for q, d, r in qr.itertuples(index=False):
    qrels.setdefault(q, {})[d] = int(r)
rows, pairs = [], []
for line in open(A.pool):
    r = json.loads(line); q, d = str(r["query_id"]), str(r["pid"]); rel = qrels.get(q, {}).get(d)
    rows.append({"query_id": q, "cand_rank_bm25": r["rank"] - 1, "doc_name": d, "bm25_score": r["score"], "judged": 1,
                 "judged_in_qrels": int(rel is not None), "rel": int(rel or 0), "correct": int((rel or 0) >= 2)})
    pairs.append((queries[q], r["text"]))
tok = AutoTokenizer.from_pretrained(A.model); model = AutoModelForSequenceClassification.from_pretrained(A.model).cuda().eval()
order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1])); scores = [0.0] * len(pairs); t0 = time.time()
with torch.no_grad():
    for i in range(0, len(order), A.batch):
        idx = order[i:i + A.batch]
        b = tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation=True, max_length=A.max_length, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(**b).logits
        assert logit.shape[-1] == 1, "the model does not have a single relevance logit"
        for j, v in zip(idx, logit.float().squeeze(-1).cpu().tolist()):
            scores[j] = v
c = pd.DataFrame(rows); c["ce_deterministic"] = scores; c["ce_mu"] = scores; c["ce_sigma"] = 0.0
c.to_csv(target, index=False)
print(f"scored {A.name} with {A.tag}: {len(c)} passages in {time.time() - t0:.0f} s", flush=True)
