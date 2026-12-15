# p53: stopping when the answer of the reader stops changing (pre-specification)

Written on 2 Dec 2026, afternoon, before any quantity of this experiment was computed. Already seen:
the answer F1 of every fixed depth and of the score-based rules (`p47`, `p49`, `p50`) and three
individual questions printed while explaining the method. Never computed: any stopping rule that
looks at the answers.

## Question

The score-based rules do not beat a fixed depth of ten with the reader, although the best cut per
question would (`p47`). Does a label-free rule that uses the reader itself come closer: passages are
added one at a time and the procedure stops when the answer no longer changes?

## Rules (fixed now, no parameter is fitted)

Answers are compared after the normalisation of the answer F1 (lower case, no punctuation, no articles).
The reader is called with k = 1, 2, 3, ... passages in re-ranker order.

- S2 (primary): stop at the smallest k >= 2 whose answer equals the answer with k - 1; cap 10 (if no
  two consecutive answers agree up to k = 10, the answer with 10 passages is used).
- S3: the same with three consecutive equal answers (k >= 3).
- G: the same as S2 on the grid k = 1, 2, 3, 5, 10 (equal to the previous grid point).

The answer delivered is the one at the stopping k. Cost is reported in two ways: passages of the final
call, and prompt tokens summed over all calls made (no caching assumed).

## Data and tests

The answers already generated for every k (`p47`, `p49`): the 1 000 evaluation questions of HotpotQA
and of Natural Questions, for every configuration of re-ranker and reader available when the script is
run. Per configuration, answer F1, paired bootstrap over the questions (10 000 resamples, two-sided):

1. S2 - k = 10 (primary; Holm over the configurations);
2. descriptive: S3 and G against k = 10; each rule against the fixed depth whose single call costs
   closest to the summed tokens of the rule; mean stopping k, summed tokens, share of questions that
   reach the cap; the bound (best k <= 10 per question) for reference.

## What each outcome would mean

If S2 is not below k = 10 at a lower summed cost, or above it, the paper can point to the reader's own
answers as a usable stopping signal. If it is below, or costs more for the same quality, that is
reported in the limitations and nothing else changes.
