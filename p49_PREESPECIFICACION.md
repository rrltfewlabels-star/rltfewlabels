# p49: the answer experiment of p47 with a second re-ranker and a reader of another family (pre-specification)

Written on 1 Dec 2026, shortly before midnight, while the answers of `p47` were still being generated
and before any of them was scored. No answer of the configurations below exists yet.

## Why

All answer experiments so far use one re-ranker (MiniLM-L6) and readers of one family (Qwen2.5, 1.5B
and 7B). A reviewer can ask whether the pattern (rules fitted on passage F1 cut too early; a generous
fixed depth answers better) depends on that configuration.

## Configurations

Same two collections and the same 1 000 evaluation queries per collection as `p47`; same prompt,
decoding (greedy, 32 new tokens) and cap of 30 passages. Answers for every number of passages 0..30.

| re-ranker | reader | status |
|---|---|---|
| MiniLM-L6 | Qwen2.5-7B-Instruct | `p47` (reference) |
| bge-reranker-v2-m3 | Qwen2.5-7B-Instruct | new |
| MiniLM-L6 | Phi-3.5-mini-instruct (Microsoft, 3.8B) | new |
| bge-reranker-v2-m3 | Phi-3.5-mini-instruct | new |

The reader of another family was chosen because its weights can be downloaded without an access
request; no answer of it was seen before the choice. With a different re-ranker the 30 candidate
passages of a query change, the set of queries does not (it depends only on the BM25 pool).

## Analysis

Exactly the protocol and the four primary comparisons of `p47_PREESPECIFICACION.md`, run separately
for each new configuration and collection, Holm over the four comparisons of each. `p49` contains its
own copy of the analysis; before it is used, its output on the reference configuration must reproduce
the output of `p47` number by number.

These runs are replications of `p47`, not new hypotheses: the paper reports, for every configuration,
the sign and the interval of the four comparisons, and says in how many of the six new
configuration-collection pairs each conclusion of `p47` holds. Disagreements are reported as such.
