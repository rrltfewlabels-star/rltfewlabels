# p47: cut-off rules fitted on answer quality instead of passage F1 (pre-specification)

Written on 1 Dec 2026, in the evening, before any of the new answers was generated.
Already seen: answers of the 7B reader on HotpotQA and Natural Questions for the cuts used by the
rules of `p34`, `p35`, `p36` and `p40` (between 10 and 13 thousand answers per collection, complete
only for 0, 1, 2, 3, 5, 10 and 20 passages). There, rules fitted on passage F1 delivered one or two
passages and answered worse than a fixed depth of ten; at an equal mean number of passages the range
rule did not differ from a fixed depth (`range@5 - k=5`).

## Question

A reader of the proposal asked whether the rule can be fitted on the quality of the answer. If the
ten labelled queries carry a reference answer, the parameter of every rule can be chosen to maximise
answer F1 on them instead of passage F1. Does that close the distance to a fixed depth of ten, and
does a score-based rule then answer better than a fixed depth fitted in the same way?

## Data

Same 1 000 evaluation queries per collection, same re-ranker (MiniLM-L6), same reader
(Qwen2.5-7B-Instruct), prompt, decoding and cap of 30 passages as `p36` and `p40`. The missing answers
are generated so that every query has an answer for every number of passages from 0 to 30
(`answers_allk.jsonl`, next to the existing `answers.jsonl`, which is not modified).

## Protocol

For each of 200 draws (seed = draw index), ten of the 1 000 queries are the labelled queries and the
other 990 are evaluated; a query is scored by its average over the draws in which it is evaluated.
This is cross-fitting inside the evaluation set (in `p34` and `p40` the labelled queries came from
outside it), so the rules fitted on passage F1 are recomputed under the same draws.

Rules, each fitted in two ways on the same ten queries:

- fixed depth k in 1..30;
- margin: keep i while s1 - si <= delta;
- range: keep i while (s1 - si) / (s1 - s200) <= rho.

Fitted on passage F1: as in the earlier scripts (best mean passage F1 on the ten queries, uncapped),
the cut is then capped at 30. Fitted on the answer: the parameter with the best mean answer F1 on the
ten queries, cuts capped at 30; ties go to the parameter that delivers fewer passages.
References without fitting: k = 5, 10, 20; the cut with the best passage F1 per query; the number of
passages with the best answer F1 per query (upper bound).

## Tests

Paired bootstrap over the 1 000 queries (10 000 resamples, two-sided), per collection, Holm over the
four primary comparisons of that collection. Answer F1:

1. margin fitted on the answer - margin fitted on passage F1;
2. margin fitted on the answer - fixed depth fitted on the answer;
3. range fitted on the answer - fixed depth fitted on the answer;
4. margin fitted on the answer - k = 10.

Secondary, descriptive: mean number of passages and prompt tokens of every rule; the same table with
20 and 50 labelled queries; exact match; fixed depth fitted on the answer against k = 10.

## What each outcome would mean

If 1 is positive and 4 is not negative, fitting on the answer repairs the weakness seen in `p36` and
`p40`. If 2 and 3 are null, a score-based cut has no advantage over a fixed depth once both are fitted
on the answer, and the paper says so. All outcomes are reported.
