"""First-stage BM25 pools for any Pyserini prebuilt index, in the format written by ``beir_pools.py``.

It differs from ``beir_pools.py`` in two points fixed in ``p28_PREESPECIFICACION.md``: the index, topic
and judgment names are given explicitly, so collections outside BEIR can be pooled, and a query is kept
when it has at least one positive judgment (no minimum grade).  Judgments are stored as they are.

Usage: python pools_generic.py <output directory> <name>=<index>:<topics>[:<qrels>] ...
"""
import csv
import json
import sys
import time
from pathlib import Path

from pyserini.search import get_qrels, get_topics
from pyserini.search.lucene import LuceneSearcher

DEPTH = 200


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


def build(name, index, topics_name, qrels_name, out):
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    topics = {str(q): v["title"] for q, v in get_topics(topics_name).items()}
    qrels = {str(q): {str(d): max(int(r), 0) for d, r in v.items()} for q, v in get_qrels(qrels_name).items()}
    searcher = LuceneSearcher.from_prebuilt_index(index); searcher.set_bm25(0.9, 0.4)
    qids = sorted(set(topics) & set(qrels))
    hits = searcher.batch_search([topics[q] for q in qids], qids, k=DEPTH + 1, threads=8)
    rows, kept, short, no_rel = [], [], 0, 0
    for q in qids:
        lst = [h for h in hits[q] if h.docid != q][:DEPTH]
        if len(lst) < DEPTH:
            short += 1; continue
        if not any(r >= 1 for r in qrels[q].values()):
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
        w = csv.writer(f); w.writerow(["query_id", "doc_name", "rel"])
        for q in kept:
            for d, r in qrels[q].items():
                w.writerow([new_id[q], d, r])
    meta = {"collection": name, "index": index, "topics": topics_name, "qrels": qrels_name, "bm25": {"k1": 0.9, "b": 0.4}, "depth": DEPTH,
            "queries_total": len(qids), "queries_kept": len(kept), "dropped_fewer_hits": short, "dropped_no_relevant": no_rel,
            "grade_scale": 1, "pairs": len(rows), "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1); parts = rest.split(":")
        index, topics_name = parts[0], parts[1]; qrels_name = parts[2] if len(parts) > 2 else topics_name
        if (root / name / "meta.json").exists():
            print("already built:", name, flush=True); continue
        try:
            build(name, index, topics_name, qrels_name, root / name)
        except Exception as e:
            print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
