# p70: the answer comparisons re-scored by a language model used as judge (pre-specification)

Written on 13 Dec 2026, before any judgment was produced (the commit time is the reference). Decided after the
results of `p64` were known.

## Why

Every answer result uses token F1 and exact match against the reference answers, which count a correct paraphrase
as an error. A reviewer can ask whether the comparisons hold under a semantic measure.

## Judge

Phi-4 (Microsoft, 14.7 billion parameters), half precision, greedy decoding, at most three new tokens, run on the
local machine; no answer leaves it. It is of another family than the readers whose answers it grades (Qwen2.5-7B
and Qwen2.5-14B). It was not tried on any answer of this study before this file was committed. The answers of
Phi-4 as a reader (`p71`) are not graded by it.

System message: "You grade short answers to questions. Reply with one word, correct or incorrect."

User message: "Question: <question>\nReference answers: <references separated by ' | '>\nCandidate answer:
<answer, at most 300 characters>\n\nThe candidate is correct if it gives the same answer as one of the references,
even with other words or more or less detail. It is incorrect if it gives another answer, no answer, or says that
the answer is not known.\nIs the candidate correct or incorrect?"

A reply that starts with "correct" counts 1 and one that starts with "incorrect" counts 0; any other reply counts
0 and their number is reported. Identical (question, answer) pairs are judged once.

## What is graded

Every stored answer of the two Qwen readers with the original system message: Part 1 (6 285 questions, the cuts of
`p62`, both re-rankers) and Part 2 (1 000 questions of HotpotQA and of Natural Questions, 0 to 30 passages, both
re-rankers). Order: Part 1 with bge-reranker-v2-m3, Part 2, Part 1 with MiniLM-L6.

## Analysis

The same comparisons as with answer F1, with the judged correctness (0 or 1) in its place, paired bootstrap over
questions, 10 000 resamples, two-sided:

- Part 1, per reader, bge-reranker-v2-m3: margin(8) - fixed 8 and margin(8) - token prefix(8);
- Part 2, per reader and configuration: margin fitted on passage F1 - fixed depth of ten, and margin fitted on
  passage F3 - margin fitted on passage F1, with the draws and the fitting of `p64`.

Reported next to the lexical results, with the share of answers on which the judge and exact match disagree. This
is a robustness analysis; the pre-specified results of `p62` and `p64` stay as reported.

## Validation of the judge

A file of 200 (question, references, answer) triples is drawn at random (seed 0) from the distinct pairs of Part 1
with bge-reranker-v2-m3 at the cuts of fixed 8 and margin(8), both readers. An author labels them correct or
incorrect without seeing the reader, the policy, the lexical score or the judgment. Reported: agreement of the
judge with the author, with a 95 percent interval, and Cohen's kappa. A second file of 100 triples drawn among the
pairs on which the judge and exact match disagree is labelled in the same way and reported apart, as a diagnostic
of the hard cases; it is not used to estimate the agreement.

Rule fixed now: if the agreement on the 200 random triples is below 0.90, the judged comparisons are reported as
unreliable and support no statement of the paper.
