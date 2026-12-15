# p36: answer quality with a stronger reader (pre-specification)

Written on 30 Nov 2026, late evening, before any answer of the larger reader was generated. Already
seen: the retrieval side of HotpotQA (`p22`, `p30`) and the answers of the small reader
`Qwen2.5-1.5B-Instruct` (`p34`, `p35`), which saturated at an answer F1 of about 0.42 from four
passages on.

## What is repeated

The same 1 000 HotpotQA queries, the same cuts (`plan.json` of `p34`, `plan35.json` of `p35`), the same
prompt, decoding and measures. Only the reader changes: `Qwen/Qwen2.5-7B-Instruct`, half precision,
on a rented RTX 4090.

## Comparisons fixed in advance

Answer F1, paired bootstrap over the 1 000 queries (10 000 resamples), Holm over the five tests:

1. `range` minus `fixed` (both fitted on 10 labelled queries with passage F1), as in `p34`.
2. `margin` minus `fixed`, as in `p34`.
3. `range@3` minus `k=3`, 4. `range@5` minus `k=5`, 5. `range@10` minus `k=10` (same mean number of
   passages, thresholds set without labels as in `p35`).

Reported whatever the outcome: the full table of `p34` and `p35` for this reader (answer F1, exact
match, passages, tokens, share of queries with all relevant passages delivered), the margin rule at
the same budgets, the recall-weighted fits, and the answer F1 by number of relevant passages delivered.

## Reading

Tests 1 and 2 ask whether the result of `p34` holds with a stronger reader. Tests 3 to 5 ask whether,
at equal context, allocating passages by the anchored rule changes the answer; with the small reader
the differences were null. A null result again is reported as "no effect on the answer at equal
context"; it does not affect the passage-level claims of the paper.
