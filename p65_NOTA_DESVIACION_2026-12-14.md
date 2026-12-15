# p65: deviation from the pre-specification in the tie-breaking rule (note of 14 Dec 2026)

The pre-specification `p65_PREESPECIFICACION.md` is not changed, and neither are the script
`p65_attncut_cv.py` nor its reports. This note was written after the results of `p65` were known.

## What differs

The pre-specification says: "Ties in validation go to the earlier epoch and then to the smaller learning rate,
as in `p59`." The script that was run selects the recipe with
`max(val, key=lambda x: (round(val[x], 9), -x[1], x[0]))`, the same line as `p59_choppy_cv.py`. With equal
validation F1 and equal epoch it takes the larger learning rate. That is the rule written in the
pre-specification of `p59` ("ties go to the fewer epochs and then to 1e-3"). The sentence of the plan of `p65`
is therefore inconsistent with itself: it names the smaller learning rate and refers to `p59`, which uses the
larger. The error is in the wording of the plan of `p65`. The script was committed together with the plan
(commit 982c09d) before any test query was scored and was not modified afterwards.

The discrepancy was found by the second review of 14 Dec 2026 (`REVISION_RESULTADOS_CODEX_2026-12-14.txt`) and
confirmed independently from the stored cells.

## Size of the effect

`p65b_tiebreak_report.py` selects the recipe under both rules from the validation values stored for every
cell and reads the test F1 of every checkpoint, also stored. Nothing is retrained. Its gate reproduces the
stored recipe and the stored cross-validated value in 100 of 100 cells for each re-ranker.

The two rules choose a different recipe in 13 of 100 cells with MiniLM-L6 and in 9 of 100 with
bge-reranker-v2-m3 (the test F1 differs in 13 and 7). Macro-average over the five collections, percent of the
oracle F1 (`out/p65b_tiebreak_minilm6.txt`, `out/p65b_tiebreak_bgem3.txt`):

| Re-ranker | n | margin | AttnCut, rule run | AttnCut, rule written |
|---|---|---|---|---|
| MiniLM-L6 | 10 | 77.29 | 76.13 | 75.95 |
| MiniLM-L6 | 30 | 78.27 | 77.47 | 77.46 |
| MiniLM-L6 | 100 | 78.43 | 77.81 | 77.81 |
| MiniLM-L6 | 300 | 79.11 | 78.21 | 78.21 |
| bge-reranker-v2-m3 | 10 | 80.94 | 79.31 | 79.38 |
| bge-reranker-v2-m3 | 30 | 81.29 | 81.33 | 81.27 |
| bge-reranker-v2-m3 | 100 | 81.83 | 82.21 | 82.21 |
| bge-reranker-v2-m3 | 300 | 82.02 | 82.54 | 82.54 |

## How the results are reported

Both columns are reported. The result under the rule written in the plan is the pre-specified one; the result
under the rule that was run is the one of the original reports and is the rule of `p59`, with which Choppy was
selected. With bge-reranker-v2-m3 and 30 labeled queries the difference to the margin rule is +0.04 under one
rule and -0.02 under the other. Neither is read as a difference between the methods. The statement "smallest n
at which AttnCut reaches the margin rule fitted with ten queries" of the original report depends on such
differences of hundredths of a point and is not used without this caveat. These are differences of means over
five training sets per collection, which also differ in the queries drawn; no interval is attached to them.
