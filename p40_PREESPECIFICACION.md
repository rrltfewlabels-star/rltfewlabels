# p40: answer quality on a second collection, Natural Questions (pre-specification)

Written on 30 Nov 2026, close to midnight, before any answer for Natural Questions was generated.
Already seen: the passage-level results of NQ (`p22`, `p30`) and the answers on HotpotQA with two
readers (`p34`, `p35`, `p36`), where the rules fitted on passage F1 answered better than a fixed depth
fitted the same way and worse than a generous fixed depth.

## Why a second collection

Every HotpotQA question needs two passages. NQ questions are mostly answered by one passage, so the
pressure towards a deep cut should be weaker. The question is whether the HotpotQA pattern holds.

## Data and pipeline

- BEIR NQ, BM25 top 200, `cross-encoder/ms-marco-MiniLM-L-6-v2` scores already computed.
- Accepted answers: the validation split of NQ-open, matched to the BEIR queries by normalised
  question text; unmatched queries are left out and counted.
- 1 000 evaluation queries (seed 0) among those with a relevant candidate and a matched answer.
  Thresholds from 10 labelled queries of the rest, five draws, fitted on passage F1.
- Rules: `fixed`, `margin`, `range` (fitted); `k` = 1, 2, 3, 5, 10, 20; `margin@m` and `range@m` with
  the threshold set without labels so that the mean cut on the other queries is m = 2, 3, 5, 10;
  `maxgap`, `adaptive-k`, `oracle` (best passage F1), `none`. Cuts capped at 30 passages.
- Reader: `Qwen/Qwen2.5-7B-Instruct`, same prompt and decoding as `p34`. Answer F1 against the best
  matching accepted answer.

## Primary tests (Holm over the four, paired bootstrap over queries)

1. `range` minus `fixed`: does the passage-level advantage reach the answer? Expected positive.
2. `margin` minus `fixed`: same.
3. `k=10` minus `range`: does a generous fixed depth answer better than the rule fitted on passage F1?
   Expected positive, as on HotpotQA.
4. `range@5` minus `k=5`: at equal mean context, does the anchored allocation change the answer?
   Expected null.

Everything else in the report is secondary and is shown whatever the outcome. If test 3 is not
positive here, the statement "the passage-level objective is misaligned with answer quality" is
limited to multi-passage questions and written that way.
