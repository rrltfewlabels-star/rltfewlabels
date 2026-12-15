# p64: the answer experiments with a larger reader (pre-specification)

Written on 10 Dec 2026, about 18:00, before any answer of this reader was generated or seen. The weights were
being downloaded while this file was written.

## Why

Every answer result so far comes from two readers of 7.6 and 3.8 billion parameters. A reviewer can ask whether a
stronger reader changes the two answer-level statements of the paper. A study in the target journal reports that
with a strong reader passing the whole candidate set matches the best selection, which would make both statements
weaker. The two statements, already seen with the earlier readers:

1. a margin threshold calibrated to the prompt tokens of a fixed depth of eight answers better than that depth with
   bge-reranker-v2-m3 (`p62`, 6 285 new HotpotQA questions, +0.0114 [+0.0041; +0.0189], Holm p = 0.0032), and worse
   with MiniLM-L6 (-0.0080);
2. rules fitted on passage F1 with ten labelled queries deliver about two passages and are numerically below a fixed
   depth of ten in seven of eight configurations; fitting on passage F3 recovers part of the difference (`p47`,
   `p49`, `p50`).

## Reader

Qwen2.5-14B-Instruct (14.8 billion parameters), half precision, not quantised. It was chosen because it is the
largest model of the family of the main reader whose weights (27.5 GB) fit without quantisation in the 48 GB of the
available card; the 32-billion model (61.0 GB) does not. No answer of this model was seen before the choice.

Its tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`) have the same hashes
as those of Qwen2.5-7B-Instruct on the model hub. The prompts and their token counts are therefore the same, and
the thresholds and token budgets of `p62_frozen.json` are used unchanged (copied to `p64_frozen.json` under the name
of this reader, committed with this file). Prompt, system message, greedy decoding with at most 32 new tokens,
batch sizes, cap of 30 passages and answer F1 are those of `p49` and `p62`; the generation functions of those
scripts are called without modification.

## Part 1: the confirmation of `p62` with this reader

Same 6 285 HotpotQA questions, same policies (fixed 8, 9, 10; margin(8), margin(10); token prefix(8), prefix(10)),
same frozen numbers. Nothing is fitted. These questions were answered by the 7B reader in `p62` and that result is
known; this part asks whether it holds for another reader and is a replication, not a test on unseen questions.

Configuration A: bge-reranker-v2-m3. Configuration C (contrast): MiniLM-L6.

Primary, configuration A, answer F1, paired bootstrap over questions, 10 000 resamples, two-sided, Holm over the two:

1. margin(8) - fixed 8;
2. margin(8) - token prefix(8).

Reading. Test 1 positive with Holm p < 0.05: the advantage over the fixed depth holds with the larger reader.
Interval including zero: it is not shown for the larger reader, and the paper states that the confirmed advantage
is specific to the 7B reader. Negative with Holm p < 0.05: reversed. Test 2 is read as in `p62`. No direction is
predicted here; the study cited above makes a smaller difference plausible.

Secondary, descriptive: the same differences in C and the difference between A and C; m = 10; exact match; mean
passages and tokens; the difference between the effect with this reader and with the 7B reader in A, paired by
question, (margin(8) - fixed 8 with 14B) minus (the same with 7B).

## Part 2: rules fitted on passage labels, judged by the answers of this reader

Same 1 000 evaluation queries of HotpotQA and of Natural Questions, both re-rankers: four configurations, answers
for every number of passages from 0 to 30. Protocol of `p47` and `p50`: 200 draws of ten labelled queries (seed =
draw index), rules fitted on the ten and scored on the other 990, a query scored by its mean over the draws in
which it is evaluated, cuts capped at 30.

Primary, per configuration, answer F1, paired bootstrap over the 1 000 queries, 10 000 resamples, two-sided, Holm
over the two:

1. margin fitted on passage F1 - fixed depth of ten (written expectation: negative);
2. margin fitted on passage F3 - margin fitted on passage F1 (written expectation: positive).

The paper reports the four differences of each test with their intervals and in how many of the four
configurations each is significant in the expected direction, next to the count for the eight earlier
configurations. A result against the expectation is reported as such and the sentence of the abstract about the
too-short cut is then restricted to the readers for which it holds.

Secondary, descriptive: the complete reports of `p49` and `p50` for this reader (rules fitted on the answer, the
other values of beta, thresholds against fixed depths at the same mean number of passages); mean answer F1 by fixed
depth from 0 to 30 and the depth with the highest mean, next to those of the 7B reader.

## Order of generation and incomplete runs

Part 1 A; Part 2 HotpotQA with bge-reranker-v2-m3, Natural Questions with bge-reranker-v2-m3, HotpotQA with
MiniLM-L6, Natural Questions with MiniLM-L6; Part 1 C. If the generation stops early, Part 1 uses the first n
questions in permutation order for which every answer needed exists and states n, as in `p62`; a configuration of
Part 2 is analysed only when its 31 000 answers exist. A failed or empty generation is scored as produced. No
question is removed after generation.

## Machine and gates before generating

All answers of this reader are generated on one machine (RTX 6000 Ada, 48 GB; torch 2.14.1, transformers 5.24.1,
the versions of the earlier generation). They are not mixed with answers of this reader from another machine.

- Token gate: the prompt tokens computed with the tokenizer of this reader equal those stored for the 7B reader,
  for all 6 285 x 30 prompts of each re-ranker in Part 1 and for 200 sampled (query, depth) pairs of each
  configuration of Part 2.
- Analysis gate: the function that computes the two primary tests of Part 2 must reproduce, on the stored answers
  of the 7B reader, the difference margin (F3) - margin (F1) printed by `p50`, to the fourth decimal, for the four
  configurations.
- Environment note, descriptive, not a condition: 100 stored answers of the 7B reader are regenerated on this
  machine and the number of identical answers is reported.
- This file, `p64_frozen.json` and `p64_larger_reader.py` are committed before the first answer file of this reader
  exists.

## Reporting

Whatever the result, it is reported with its interval. The earlier results are not replaced: the new reader is
added to the tables.
