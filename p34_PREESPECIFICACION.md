# p34: answer quality of a language model under each cut-off rule (pre-specification)

Written on 30 Nov 2026, about 20:00, before any answer was generated. The retrieval side of HotpotQA
(passage-level F1 of the rules) has been seen in `p22` and `p30`; no generated answer has been seen.

## Question

All previous analyses score a cut by the F1 of the delivered passages. This one asks whether the cut
changes the answer of a language model that reads the delivered passages, and at what context cost.

## Data and pipeline

- Collection: HotpotQA as in BEIR (test split = the 7 405 development questions), BM25 top 200, scores
  of `cross-encoder/ms-marco-MiniLM-L-6-v2` already computed (`~/replica_cohen/ood2/out_minilm6`).
- Evaluation queries: 1 000 queries drawn at random (seed 0) among those with a relevant passage in
  the 200 candidates. Gold answers from the HotpotQA development file, matched by question id.
- Labelled queries for the thresholds: 10 queries drawn from the remaining ones, five draws
  (seeds 0 to 4). Each draw gives a fixed depth, a margin delta and a range threshold rho, fitted as in
  `p22` (exact search maximising mean passage F1).
- Rules: `fixed` (depth fitted on the 10 labelled queries), `margin`, `range`, `maxgap`, `adaptive-k`
  (largest gap + 5), the conventional `k=5` and `k=10`, and two references: `oracle` (the cut with the
  best passage F1) and `none` (no passages).
- Context: the delivered passages in re-ranker order, title and text. A cut larger than 30 passages is
  capped at 30 for every rule; the share of capped cuts is reported per rule.
- Reader: `Qwen/Qwen2.5-1.5B-Instruct`, greedy decoding, at most 32 new tokens, one fixed prompt
  asking for a short answer from the passages. The model was chosen because it fits a 6 GB GPU; it is
  small, and the result is stated as holding for this reader.

## Measures

- Answer F1 (token overlap with the gold answer, the HotpotQA normalisation) is the primary measure.
  Exact match and "the gold answer string appears in the output" are reported too.
- Context size: mean number of passages and of tokens delivered.

## Comparisons

Per query, the answer F1 of a fitted rule is the mean over the five draws.

- **Primary (two tests, Holm-adjusted):** (A) `range` minus `fixed`, (B) `margin` minus `fixed`, mean
  difference in answer F1 over the 1 000 queries, paired bootstrap (10 000 resamples). A comparison is
  confirmed if the difference is positive and the adjusted p < 0.05.
- **Secondary (reported whatever the outcome):** each fitted rule against `k=5`, `k=10`, `maxgap` and
  `adaptive-k`; exact match; context size of every rule; answer F1 per context token; `oracle` and
  `none` as reference points; the same table for the 2 passage-F1 strata (queries where the rule's
  passage F1 is above or below that of `fixed`).

## What would count against us

A null or negative primary difference means that the passage-level advantage does not reach the answer
of this reader; it is reported as such. A positive passage-level difference with equal answer quality
and smaller context is a different, weaker claim (efficiency), and is only made from the secondary
context-size numbers.
