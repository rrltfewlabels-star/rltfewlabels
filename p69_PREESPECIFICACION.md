# p69: sensitivity of the confirmation to the system message (pre-specification)

Written on 13 Dec 2026, about 00:40, before any answer with the new system messages was generated. This analysis
was decided after the results of `p64` were seen, and is reported as a sensitivity analysis, not as a confirmation.

## What was seen

With Qwen2.5-14B the confirmed difference of `p62` reverses: margin(8) - fixed 8 = -0.0245 [-0.0322; -0.0170] with
bge-reranker-v2-m3 on the 6 285 questions (`out/p64_confirm_bgem3.txt`), against +0.0114 with the 7B reader. An
exploratory look showed that the 14B reader replies exactly "yes" or "no" much more often than the references do
(6.2 percent of the references; 20.4 percent of its answers with eight passages and 26.8 percent at the cuts of
the margin rule; 9.1 and 9.8 percent for the 7B reader), and that the loss is in the 4 493 questions where the
margin rule cuts below eight (-0.0361) and not where it cuts above (+0.0047). Regenerating 400 answers per reader
one prompt at a time gave the stored answers in 198 or 199 of 200, so batching with padding is not the cause.

The system message of all answer experiments is: "You answer questions using the passages provided. Reply with the
short answer only: a name, a number, a date, yes or no. Do not explain." The list may lead the larger reader to
reply "no" when the passages do not hold the answer.

## Question

Does the sign of margin(8) - fixed 8, for each reader, depend on that list?

## Design

Same 6 285 questions, re-ranker bge-reranker-v2-m3, same cuts as `p62` for every policy (the cuts are computed
from the scores and from the prompt lengths of the original message, so that every policy keeps exactly the
passages it kept in `p62` and `p64`; a shorter system message shifts every prompt by the same number of tokens).
Readers Qwen2.5-7B and Qwen2.5-14B. Decoding, batching, machine and software as in `p64`. Two system messages:

- B (the test): "You answer questions using the passages provided. Reply with the short answer only. Do not
  explain."
- C (secondary): "You answer questions using the passages provided. Reply with the short answer only. If the
  passages do not contain the answer, reply with your best guess. Do not explain."

Order of generation: 14B with B, 7B with B, 14B with C, 7B with C.

## Analysis

For each reader and message, answer F1, paired bootstrap over questions, 10 000 resamples, two-sided: margin(8) -
fixed 8, and margin(8) - token prefix(8). Reported with the same table as `p62`. Added, descriptive: the share of
answers that are exactly "yes" or "no" under each policy; the change of the difference with the message, paired
by question, (margin(8) - fixed 8 with the new message) minus (the same with the original message).

Reading, fixed now. For the 14B reader with message B: an interval that includes zero or is positive means that
the reversal depends on the wording of the system message; a negative interval means that it does not. For the 7B
reader: a positive interval means that the result of `p62` does not depend on the list; an interval that includes
zero or is negative means that it does. Whatever comes out, the paper states that the comparison between the
margin threshold and a fixed depth of comparable cost depends on the reader and, if so, on the prompt. No message
is chosen afterwards as "the" result; the pre-specified result of `p62` and of `p64` stay as reported.

## Gates

- The (question, depth) pairs generated are exactly those of `p62`.
- The prompt tokens of every pair differ from those of the original message by one constant per message.
- This file, `p69_frozen.json` and `p69_prompt_sensitivity.py` are committed before the first answer exists.

## Incomplete runs

As in `p62`: the first n questions in permutation order with every answer needed, n stated.
