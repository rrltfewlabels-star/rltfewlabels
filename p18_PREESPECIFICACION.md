# Pre-specification: threshold-on-drop truncation rule on out-of-domain collections

Written on 26 Nov 2026, before any truncation result on the BEIR collections was looked at. The rule
was found in an exploratory analysis on TREC DL 2019 and 2020 (`p17_threshold_rules.py`); those two
collections are therefore selection data and this document fixes the confirmation.

**Data.** BM25 top-200 pools of `colab/beir_pools.py` for trec-covid, scifact, nfcorpus, fiqa and
dbpedia-entity, scored by the BERT-L2 deterministic model of seed 1 (trained on MS MARCO, nothing
trained on these collections). Relevant = grade >= 2 after the scaling of `beir_pools.py`. A query is
kept if it has at least one relevant passage among its 200 candidates.

**Rules.** Lists ordered by the deterministic score s_1 >= ... >= s_200.
- `thr_drop` (ours): keep passages with s_1 - s_i <= delta.
- `greedy` : the fixed depth with the best mean F1 on the training queries.
- `thr_raw`: keep passages with s_i >= tau.
- `fixed20`, `maxgap` (largest consecutive gap within the first 180 positions): no parameter.
One parameter per rule, fitted on the training folds over the same grid as in `p17` (300 quantiles
between 0.3 and 0.999 of the training values); 10 repetitions of 5-fold cross-validation within each
collection, folds from `RandomState(rep)`.

**Primary comparison.** Per-query F1 of `thr_drop` minus `greedy`, all kept queries of the five
collections pooled, two-sided paired t-test, alpha = 0.05. Confirmed if the difference is positive
and p < 0.05.

**Secondary (reported whatever the outcome).** The same difference per collection (five tests, Holm);
`thr_drop` minus `thr_raw`, `fixed20` and `maxgap`; and zero-shot transfer: delta and the fixed depth
fitted on all TREC DL 2019 + 2020 queries (seed 1) and applied unchanged to each collection.

**Not done before writing this.** The file `ood_truncation.json` (Choppy on trec-covid) exists on
the rented machine and has not been opened.
