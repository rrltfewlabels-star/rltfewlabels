# Pre-specification: third confirmation, the range-normalised rule on four unused collections

Written on 28 Nov 2026 (about 16:45, UTC-3), before any of the collections below was downloaded,
pooled or scored. Everything analysed so far (TREC DL 2019/2020 and 22 BEIR collections) is selection
data for this test.

**Why.** In the second confirmation (`p27`) the range-normalised rule was a secondary analysis: it was
slightly better than the margin rule for the three re-rankers (+0.003, +0.005, +0.007 F1). That
observation was made on data already examined, so it is tested here on new data.

**Data.** BM25 top-200 pools (Pyserini prebuilt indexes, k1 = 0.9, b = 0.4) of four collections that
were never used: `beir-v1.0.0-signal1m` (test), `beir-v1.0.0-bioasq` (test), `miracl-v1.0-en` (dev) and
BRIGHT (twelve subsets). BRIGHT counts as ONE collection: its statistic is the mean of the twelve
subset-level means, as was done for cqadupstack. The macro-average is over four collections. A
collection whose index cannot be downloaded or searched is dropped, and that is reported; no other
collection is substituted. The pool builder (`colab/pools_generic.py`) keeps every query that has 200
hits and at least one positive judgment (the earlier builder required a grade of 2 or more after
scaling; that filter is not applied here). For BRIGHT the per-query lists of excluded documents are not
applied.

**Re-rankers.** The same three as in `p27`, analysed separately: BERT-L2 seed 1,
`cross-encoder/ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base`, with the scoring scripts unchanged.

**Relevance, metric, fitting and protocol.** As in `p22_PREESPECIFICACION.md`: positive judgment =
relevant; F1 with R = relevant passages among the 200 candidates; queries without a relevant candidate
are excluded; exact threshold search; 200 draws of n labelled queries; n in {5, 10, 20}; script
`p22_few_label_confirmation.py` unchanged. Rules: `fixed(n)`, `raw(n)`, `drop(n)` (margin:
s_1 - s_i <= delta), `range(n)` ((s_1 - s_i) / (s_1 - s_200) <= rho), `maxgap`, `adaptive-k`.

**Primary comparisons** (n = 10), for each of the three re-rankers: macro-average difference in F1 of
(A) `range(10)` minus `fixed(10)` and (B) `range(10)` minus `drop(10)`; stratified bootstrap over
queries (10 000 resamples; the BRIGHT subsets are strata with weight 1/12 of a collection). Six tests,
Holm-adjusted over the six; a comparison is confirmed for a re-ranker if the difference is positive and
the adjusted p < 0.05.

**Secondary (reported whatever the outcome).** `drop(10)` minus `fixed(10)` (a third replication of the
earlier primary test), `range(10)` and `drop(10)` minus `maxgap` and minus `adaptive-k`, n = 5 and 20,
per-collection tables, and the number of queries kept per collection.

**What would count against the proposal.** If (B) is not confirmed, the range-normalised rule is not
claimed to improve on the margin rule. If (A) is not confirmed for two or more re-rankers, the paper
states that the advantage over fixed depth did not replicate on these collections.
