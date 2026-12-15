# Pre-specification: second confirmation, new collections and stronger re-rankers

Written on 27 Nov 2026 (about 06:20, UTC-3). The candidate files of the collections below were copied
to the workstation during the night by an unattended loop; no truncation statistic has been computed
on them and none of them has been opened for reading. Everything else (TREC DL 2019/2020 and eleven
BEIR collections) is selection data by now.

**Data.** BM25 top-200 pools (`colab/beir_pools.py`, unchanged) of robust04, trec-news, fever, quora
and the twelve cqadupstack forums. cqadupstack counts as ONE collection: its statistic is the mean of
the twelve forum-level means (the BEIR convention). So the macro-average is over five collections.
Known limitation, fixed before the analysis: the pool builder keeps a query only if it has a judgment
of grade >= 2 after scaling, so robust04 (82 of 249 queries) and trec-news (54 of 57) are the subsets
with at least one highly relevant document; the binary collections are unaffected.

**Re-rankers.** Three, analysed separately: BERT-L2 seed 1 (ours, trained on MS MARCO),
`cross-encoder/ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base` (public checkpoints, raw logit).

**Relevance, metric, rules, fitting and protocol.** Exactly as in `p22_PREESPECIFICACION.md`: positive
judgment = relevant; F1 with R = relevant passages among the 200 candidates; rules `drop(n)`,
`fixed(n)`, `raw(n)`, `adaptive-k` (largest gap in the first 180 positions plus 5) and `maxgap`; exact
threshold search; 200 draws of n labelled queries; n in {5, 10, 20}.

**Primary comparisons** (n = 10), for each of the three re-rankers: macro-average difference in F1 of
(A) `drop(10)` minus `fixed(10)` and (B) `drop(10)` minus `adaptive-k`, stratified bootstrap over
queries (10 000 resamples; for cqadupstack the forums are the strata and enter with weight 1/12 of a
collection). Six tests, Holm-adjusted; a comparison is confirmed for a re-ranker if the difference is
positive and the adjusted p < 0.05.

**Secondary (reported whatever the outcome).** `drop(10)` minus `raw(10)` and minus `maxgap`; the
range-normalised rule found in the exploratory screening `p24`, `range(10)`: keep passages with
(s_1 - s_i) / (s_1 - s_200) <= rho, compared with `drop(10)`; n = 5 and 20; per-collection tables.
