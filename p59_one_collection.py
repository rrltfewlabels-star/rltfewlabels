"""Runs p59_choppy_cv.py for a single collection, so that the collections can be trained in parallel processes.

The protocol, the code of every cell and the seeds are those of p59_choppy_cv.py, which is imported unchanged; a
cell depends only on its collection, its number of labelled queries and its seed, not on the order in which the
cells are run.  This wrapper restricts the list of collections to one and writes the cells to a file of its own,
out/p59_choppy_cv_<re-ranker>__<collection>.jsonl.  The stage gate retrains two cells of that collection with the
fixed recipe and compares them with the values stored by p51 or p52, which shows how far the machine in use is
from the one that produced those files.  The stage merge writes the file that the report of p59 reads: the cells
already in out/p59_choppy_cv_<re-ranker>.jsonl for the collections it holds completely, and the per-collection
files for the others.

Usage: RR=minilm6|bgem3 python p59_one_collection.py gate|train <collection> [--device cuda]
       RR=minilm6|bgem3 python p59_one_collection.py merge
"""
import json
import os
import sys

STAGE = sys.argv[1]; NAME = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None; DEVICE = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
sys.argv = [sys.argv[0], "train", "--device", DEVICE]
import p59_choppy_cv as m  # noqa: E402

RR = os.environ.get("RR", "minilm6"); ALL = [name for _, name in m.b.COLLECTIONS]; PER = 5 * len(m.SIZES)


def part(name):
    return m.HERE / "out" / f"p59_choppy_cv_{RR}__{name}.jsonl"


def merge():
    main = [json.loads(line) for line in open(m.LOG)] if m.LOG.exists() else []; out, source = [], {}
    for name in ALL:
        own = [r for r in main if r["collection"] == name]; other = [json.loads(line) for line in open(part(name))] if part(name).exists() else []
        rows = own if len(own) == PER else other; source[name] = f"{'sequential run' if rows is own else 'per-collection run'}, {len(rows)} cells"; out += rows
    assert len({(r["collection"], r["n"], r["seed"]) for r in out}) == len(out), "a cell appears twice"
    if main:
        os.replace(m.LOG, m.HERE / "out" / f"p59_choppy_cv_{RR}__sequential_before_merge.jsonl")
    with open(m.LOG, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(f"{RR}: {len(out)} cells written to {m.LOG.name}; " + "; ".join(f"{k}: {v}" for k, v in source.items()))


if __name__ == "__main__":
    if STAGE == "merge":
        merge()
    else:
        assert NAME in ALL, f"collection must be one of {ALL}"; m.b.COLLECTIONS = [c for c in m.b.COLLECTIONS if c[1] == NAME]; m.LOG = part(NAME)
        {"gate": m.gate, "train": m.train}[STAGE](); print("P59_DONE" if STAGE == "train" else "GATE_END", RR, NAME, flush=True)
