# p62: confirmation on questions that no reader has answered (pre-specification)

Written on 2 Dec 2026, about 22:15, before any answer of this experiment was generated. Already seen, all on the
1 000 evaluation questions of HotpotQA used so far: at comparable prompt tokens a margin threshold was above a fixed
depth of eight with bge-reranker-v2-m3 and Qwen2.5-7B (+0.026 in `p56b`, the best of six budgets looked at; +0.014
at ten) and above a token-budget reference that ignores the scores (+0.019 in `p61`), and below both with MiniLM-L6.
Those analyses were retrospective. This experiment tests the same comparison, with everything fixed in advance, on
other questions.

## Questions

HotpotQA. The questions with a relevant passage among the 200 candidates are permuted with
`RandomState(0).permutation` as in `p34`; the first 1 000 are the evaluation questions of all earlier experiments.
The other 6 285 were used only to fit rules and train Choppy on passage labels; no reader has answered them. All
6 285 are used, in the order of the permutation. No question is removed after generation.

## Fixed before generation (file `p62_frozen.json`, committed)

From the 1 000 earlier questions, using re-ranker scores and prompt lengths only (no relevance label, no answer):
for each re-ranker and each budget m in {8, 10}, the margin `delta` and the token budget `B` whose mean prompt
tokens are closest to the mean prompt tokens of the fixed depth m. Cuts are between 1 and 30.

- fixed m: the first m passages;
- margin(m): the passages with `s1 - si <= delta`, at least one;
- token prefix(m): the largest k whose prompt has at most `B` tokens, at least one. It uses the order of the
  re-ranker and the lengths, not the scores.

Reader Qwen2.5-7B-Instruct, prompt, greedy decoding with at most 32 new tokens, and answer F1 as in `p49`. Nothing
is fitted on the new questions.

## Configurations

A: bge-reranker-v2-m3 (where the advantage appeared). C: MiniLM-L6 (where the threshold lost; the written
expectation is a difference that is not positive). Both on the same 6 285 questions. Extension, secondary, only if
resources allow and reported as such: Phi-3.5-mini with bge-reranker-v2-m3 on the first 3 000 questions.

## Tests

Answer F1, paired bootstrap over questions, 10 000 resamples, two-sided.

Primary, configuration A, Holm over the two:
1. margin(8) - fixed 8;
2. margin(8) - token prefix(8).

Three statements are kept apart. (i) Better than the fixed depth: test 1 positive with Holm p < 0.05. (ii) Better
than the length reference: test 2 positive with Holm p < 0.05; if it is not, nothing is concluded about where the
advantage comes from. (iii) At comparable cost: the mean prompt tokens of margin(8) on the new questions are within
3 percent of those of fixed 8; if they are higher, the comparison with fixed 9 is reported as a sensitivity check
(that depth is generated too).

Secondary, descriptive: the same two differences in C; the difference between the effects of A and C,
(margin(8) - fixed 8 in A) minus (the same in C), paired by question; everything with m = 10; exact match; mean
passages and tokens of every policy.

## Sample size

On the 1 000 earlier questions the per-question difference between the frozen policies has a standard deviation of
0.31 to 0.33. With 6 285 questions the standard error is about 0.004: power of about 0.9 for a true difference of
0.015 at the Holm level of the smaller p-value, and a 95 percent half-width of about 0.008. The retrospective +0.026
was the best of six budgets and is expected to shrink.

## Incomplete generation

If the generation does not finish, the report uses the first n questions in permutation order for which every
answer needed by every policy of that configuration exists, and states n. A failed or empty generation is scored as
the answer it produced.

## Gates before generating

- For the 1 000 earlier questions the script must compute, for a sample of stored (question, depth) pairs, the same
  number of prompt tokens that `p49` stored.
- Regenerating a sample of stored pairs must give the stored answers (as checked on 2 Dec: 619 of 620).
- `p62_frozen.json` and this file are committed before the first answer file exists.

## Reporting

Whatever the result, it is reported: confirmed, not confirmed (interval including zero) or reversed.
