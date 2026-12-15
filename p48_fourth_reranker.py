"""Summary of the three confirmations for a fourth re-ranker, bge-reranker-v2-m3 (descriptive).

Runs the analysis of p30_summary_all_confirmations.py, unchanged, on the lists scored with
BAAI/bge-reranker-v2-m3 (directories out_bgem3).  The source of p30 is executed with the list of
re-rankers replaced, so the two summaries cannot drift apart.  This re-ranker was added after the
three confirmations were closed and is not part of any pre-specified test.

Usage: python p48_fourth_reranker.py > out/p48_fourth_reranker.txt
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "p30_summary_all_confirmations.py"
code = SRC.read_text(); old = 'RERANKERS = [("BERT-L2", "out"), ("MiniLM-L6", "out_minilm6"), ("bge-reranker-base", "out_bgebase")]'
assert code.count(old) == 1 and code.count('"p30_summary_tests.csv"') == 1
code = code.replace(old, 'RERANKERS = [("bge-reranker-v2-m3", "out_bgem3")]').replace('"p30_summary_tests.csv"', '"p48_summary_tests.csv"')
exec(compile(code, str(SRC), "exec"), {"__file__": str(SRC), "__name__": "__main__"})
