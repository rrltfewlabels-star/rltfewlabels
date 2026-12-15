# p73: the rules fitted on passage labels under the system message without the list of answer types (pre-specification)

Written on 13 Dec 2026, before any answer of this experiment was generated (the commit time is the reference).
Decided after the results of `p64` were known and proposed by a second review (its control of the per-query cut),
extended here to every depth. When this was written no answer of `p69` had been copied, scored or looked at.

## Why

The central statement of the answer study is that a cut fitted on passage F1 is too short for the reader. With the
14B reader the loss against a fixed depth of ten is two to four times that of the 7B reader, and the control "best
cut of passage F1 of each query against a fixed depth of ten" changed sign on HotpotQA (`out/p64_allk_*.txt`,
`out/p64_common_range_*.txt`). The 14B reader also replies "yes" or "no" far more often with short contexts. `p69`
studies the system message on the confirmation of `p62`, where only a few depths per question exist. This
experiment asks the same for the statements about the rules fitted on passage labels.

## Design

HotpotQA, bge-reranker-v2-m3, the 1 000 evaluation queries, answers for every number of passages from 0 to 30,
readers Qwen2.5-14B and Qwen2.5-7B, system message B of `p69`: "You answer questions using the passages provided.
Reply with the short answer only. Do not explain." Decoding, batching, machine and software as in `p64`; the
generation function of `p49` is called without modification. Order: 14B, then 7B. One collection and one re-ranker
only, the configuration where the control changed sign and where the confirmation of `p62` was run.

## Analysis

Answer F1, paired bootstrap over the 1 000 queries, 10 000 resamples, two-sided. For each reader:

1. margin fitted on passage F1 with ten labelled queries - fixed depth of ten (draws and fitting of `p64`);
2. margin fitted on passage F3 - margin fitted on passage F1;
3. the cut with the best passage F1 of each query, chosen with its own labels among cuts 1 to 30 (smallest among
   ties) - fixed depth of ten. This cut is a diagnostic of the fitting measure, not a rule that could be deployed.

Each is reported under message B, next to its value under the original message. Whether the message changes a
difference is read from the paired contrast, the difference under message B minus the same difference under the
original message, question by question, with its 95 percent interval: an interval that excludes zero is evidence of
a change, one that includes zero means that no change was detected at this precision. The sign of each difference
under each message is reported separately. Also descriptive: mean answer F1 and share of answers that are exactly
"yes" or "no", by depth and message.

Reading, fixed now. If comparison 1 stays negative under message B for both readers, the statement that a cut
fitted on passage F1 is too short does not depend on the list of answer types in these two readers. If it does not,
the paper says for which reader and message it holds. No message is chosen afterwards as the result; the
pre-specified results of `p47`, `p49`, `p50` and `p64` stay as reported.

## Gates

- The report function, applied to the answers of the original message, must reproduce the two primary differences
  printed by `p64` and `p50` and the mean of the per-query control printed by the common-range report of `p55`.
- The prompt tokens of every (query, depth) pair differ from those of the original message by one constant.
- This file and `p73_message_all_depths.py` are committed before the first answer exists.

## Incomplete runs

A reader is analysed only when its 31 000 answers exist.
