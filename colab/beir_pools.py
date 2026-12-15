"""First-stage BM25 pools for out-of-domain collections (BEIR), in the format of the TREC DL pools.

For each collection the script searches the prebuilt Pyserini index ``beir-v1.0.0-<name>.flat`` with
the default BM25 parameters (k1 = 0.9, b = 0.4) and keeps the top ``DEPTH`` passages of every test
query, with their text.  Two conventions keep the downstream analysis identical to the one used for
TREC DL:

* relevance grades: the analysis treats grade >= 2 as relevant.  Collections with graded judgments
  (0, 1, 2) are kept as they are; collections with binary judgments are stored with grades 0 and 2
  (nDCG is unchanged by this constant factor);
* query identifiers are replaced by consecutive integers; the original identifiers are kept in
  ``qid_map.json``.

Queries with fewer than ``DEPTH`` hits or without any relevant judgment are left out and counted in
``meta.json``.  It runs in the separate Pyserini environment.

Usage: python beir_pools.py <output directory> [collection ...]
"""
import csv
import json
import sys
import time
from pathlib import Path

from pyserini.search import get_qrels, get_topics
from pyserini.search.lucene import LuceneSearcher

DEPTH = 200
DEFAULT = ["trec-covid", "scifact", "nfcorpus", "fiqa", "dbpedia-entity"]


def passage_text(doc):
    """Title and body of an indexed document as one string."""
    raw = doc.raw()
    try:
        j = json.loads(raw)
        parts = [str(j.get("title") or "").strip(), str(j.get("text") or j.get("contents") or "").strip()]
        text = " ".join(p for p in parts if p)
    except (ValueError, AttributeError):
        text = raw
    return text or doc.contents()


def build(name, out):
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    topics = {str(q): v["title"] for q, v in get_topics(f"beir-v1.0.0-{name}-test").items()}
    qrels = {str(q): {str(d): max(int(r), 0) for d, r in v.items()} for q, v in get_qrels(f"beir-v1.0.0-{name}-test").items()}
    top = max(r for v in qrels.values() for r in v.values())
    scale = 2 if top == 1 else 1
    searcher = LuceneSearcher.from_prebuilt_index(f"beir-v1.0.0-{name}.flat"); searcher.set_bm25(0.9, 0.4)
    qids = sorted(set(topics) & set(qrels))
    hits = searcher.batch_search([topics[q] for q in qids], qids, k=DEPTH + 1, threads=8)
    rows, kept, short, no_rel = [], [], 0, 0
    for q in qids:
        lst = [h for h in hits[q] if h.docid != q][:DEPTH]
        if len(lst) < DEPTH:
            short += 1; continue
        if not any(r * scale >= 2 for r in qrels[q].values()):
            no_rel += 1; continue
        kept.append(q); new = str(len(kept))
        for rank, h in enumerate(lst, 1):
            rows.append({"query_id": new, "rank": rank, "pid": h.docid, "score": float(h.score), "text": passage_text(searcher.doc(h.docid))})
    assert rows and all(r["text"] for r in rows), "passages without text"
    with open(out / f"pool_top{DEPTH}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    new_id = {q: str(i) for i, q in enumerate(kept, 1)}
    json.dump({new_id[q]: topics[q] for q in kept}, open(out / "queries.json", "w"), indent=1)
    json.dump({new_id[q]: q for q in kept}, open(out / "qid_map.json", "w"), indent=1)
    with open(out / "qrels.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["query_id", "doc_name", "rel"])     # document identifiers may contain commas
        for q in kept:
            for d, r in qrels[q].items():
                w.writerow([new_id[q], d, r * scale])
    import pyserini
    meta = {"collection": name, "index": f"beir-v1.0.0-{name}.flat", "topics": f"beir-v1.0.0-{name}-test", "bm25": {"k1": 0.9, "b": 0.4},
            "depth": DEPTH, "queries_total": len(qids), "queries_kept": len(kept), "dropped_fewer_hits": short, "dropped_no_relevant": no_rel,
            "max_grade_original": top, "grade_scale": scale, "pairs": len(rows), "pyserini": getattr(pyserini, "__version__", "n/a"),
            "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in (sys.argv[2:] or DEFAULT):
        if (root / name / "meta.json").exists():
            print("already built:", name, flush=True); continue
        build(name, root / name)
