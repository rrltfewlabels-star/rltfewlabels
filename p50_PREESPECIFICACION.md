# p50: fitting the cut on a recall-weighted passage measure, without answers (pre-specification)

Written on 2 Dec 2026, shortly after midnight. The answers of `p47` were still being generated and
none of the new ones had been scored.
Already seen (from `p36`, `p40`, `p46`): rules fitted on passage F1 deliver one or two passages; a
fixed depth of ten answers better; answer F1 grows strongly with the number of relevant passages
delivered.

## Question

Fitting on the answer (`p47`) needs a reader and reference answers for the labelled queries. A
cheaper alternative keeps the passage labels and changes the measure: F-beta with beta > 1 penalises
a missing relevant passage more than an extra one,

    F_beta = (1 + beta^2) a / (k + beta^2 R),

with a relevant passages delivered, k delivered and R relevant among the 200 candidates (beta = 1 is
the F1 used everywhere else). Does fitting the rules on F-beta, with the same ten labelled queries,
recover the answer quality of a generous fixed depth?

## Protocol

The cross-fitting of `p47`: 200 draws of ten labelled queries inside the 1 000 evaluation queries of
each collection, cuts capped at 30, answers of the reference configuration (MiniLM-L6, Qwen2.5-7B)
for every number of passages. Fixed depth, margin and range are fitted on F-beta of the ten queries
for beta = 1, 2, 3 and 5. The primary value is beta = 3, fixed now; the others show the trend.

## Tests

Answer F1, paired bootstrap over the 1 000 queries (10 000 resamples, two-sided), per collection,
Holm over the three primary comparisons of that collection:

1. margin fitted on F3 - margin fitted on F1;
2. margin fitted on F3 - k = 10;
3. margin fitted on F3 - fixed depth fitted on F3.

Secondary, descriptive: the same for the range rule and for beta = 2 and 5; mean passages and prompt
tokens of every rule; the difference to the rules fitted on the answer in `p47`; the same table for the
other configurations of `p49`.

## Quality against cost, without labels (descriptive)

For every mean budget m = 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, the margin and the range threshold that
deliver m passages on average over the 1 000 queries (found from the scores alone, no labels) are
compared with the fixed depth k = m: answer F1 and its paired bootstrap interval. `p35` and `p40` did
this for a few budgets; here the answers exist for every depth, so the whole curve is drawn.

## What each outcome would mean

If 1 is positive and 2 is not negative, the paper can recommend fitting on F3 instead of F1 as a
remedy that needs no reader. If 2 stays negative, changing the measure is not enough and that is
reported. Test 3 says whether a score-based cut helps beyond the depth once the measure is right.
