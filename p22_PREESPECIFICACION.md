# Pre-specification: few-label calibration of the drop threshold on six unseen collections

Written on 26 Nov 2026 (about 21:50, UTC-3). At this moment the six collections below have been
pooled and scored on the rented machine (`/root/replica_cohen/ood2/`), but no file of them has been
copied to the workstation and no truncation statistic has been computed on them. The rule and the
protocol were chosen on TREC DL 2019/2020 and on five other BEIR collections (`p17` to `p21`), which
are selection data.

**Data.** BM25 top-200 pools (`colab/beir_pools.py`, unchanged) of the BEIR test sets arguana,
scidocs, webis-touche2020, climate-fever, nq and hotpotqa, scored by the deterministic BERT-L2
re-ranker of seed 1 (trained on MS MARCO only). Queries with fewer than 200 BM25 hits are dropped by
the pool builder; the counts are reported.

**Relevance and metric.** A passage is relevant if its original judgment is positive (stored grade
>= 1; this is the BEIR convention and differs from the grade >= 2 used in `p18`). F1 of a cut at k is
2 * hits(k) / (k + R) with R = number of relevant passages among the 200 candidates, the definition
of the truncation literature (AttnCut, Meng et al.). A query is kept if R >= 1.

**Rules.**
- `drop(n)`: keep passages with s_1 - s_i <= delta; delta fitted on n labelled queries.
- `fixed(n)`: the depth with the best mean F1 on the n labelled queries.
- `raw(n)`: keep passages with s_i >= tau; tau fitted on n labelled queries. A threshold on any
  monotone calibration of the score is the same rule, so this stands for a tuned threshold on
  calibrated probabilities.
- `adaptive-k`: largest gap between consecutive scores within the first 180 positions, plus B = 5
  passages (as published); `maxgap`: the same without the buffer. No labels.
Fitting is exact: every value of the statistic observed in the n labelled queries is a candidate
threshold, plus one above the maximum; ties are broken towards the larger threshold (shorter list).

**Protocol.** For each collection and n in {5, 10, 20}: 200 draws; draw d takes the first n queries
of `RandomState(d).permutation(n_queries)` as labelled and evaluates on all the others. The F1 of a
query under a rule is its mean over the draws in which it is evaluated.

**Primary comparisons** (n = 10; two tests, Holm): the macro-average over the six collections of the
per-collection mean difference in F1, (A) `drop(10)` minus `fixed(10)` and (B) `drop(10)` minus
`adaptive-k`. Each is tested with a stratified bootstrap over queries (10 000 resamples, queries
resampled within each collection, seed 0): two-sided p = 2 * min(share <= 0, share >= 0). Confirmed
if the difference is positive and the Holm-adjusted p < 0.05.

**Secondary (reported whatever the outcome).** The same for `drop(10)` minus `raw(10)` and minus
`maxgap`; n = 5 and n = 20; per-collection differences with paired t-test and Holm over the six;
sign counts; percent of oracle of every rule; the same analysis with R = all judged relevant and
with seeds 2 and 3 of the re-ranker if they are scored later.
