"""Label curve of p51 for a second re-ranker, bge-reranker-v2-m3 (descriptive).

Runs p51_choppy_label_curve.py, unchanged, on the lists scored with BAAI/bge-reranker-v2-m3
(directories out_bgem3).  The source of p51 is executed with the score directory, the output names
and the re-ranker name replaced, so the two experiments cannot drift apart.  The protocol and the
two summaries are those of p51_PREESPECIFICACION.md; this run was decided after the results of p51
with MiniLM-L6 were seen and is a robustness check, not a pre-specified test.

Usage: python p52_choppy_label_curve_bgem3.py train|report [--device cuda]
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "p51_choppy_label_curve.py"
code = SRC.read_text()
for old, new, times in (('"out_minilm6"', '"out_bgem3"', 1), ("p51_smoke.jsonl", "p52_smoke.jsonl", 1), ("p51_choppy_label_curve.jsonl", "p52_choppy_label_curve_bgem3.jsonl", 1), ("held-out queries, MiniLM-L6,", "held-out queries, bge-reranker-v2-m3,", 1)):
    assert code.count(old) == times, old
    code = code.replace(old, new)
exec(compile(code, str(SRC), "exec"), {"__file__": str(SRC), "__name__": "__main__"})
