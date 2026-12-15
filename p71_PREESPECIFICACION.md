# p71: the confirmation of p62 with a third reader of another family (pre-specification)

Written on 13 Dec 2026, before any answer of this reader was generated or seen (the commit time is the reference).
Decided after the results of `p64` were known.

## Why

The confirmation of `p62` (margin(8) - fixed 8 = +0.0114 with Qwen2.5-7B and bge-reranker-v2-m3) reversed with
Qwen2.5-14B (-0.0245, `out/p64_confirm_bgem3.txt`). Two readers of one family now disagree. A reader of another
family and of the size of the larger one shows whether the reversal belongs to that model or appears again.

## Reader

Phi-4 (Microsoft, 14.7 billion parameters, 27.3 GB of weights, MIT licence, open download), half precision, not
quantised. Chosen because it is of another family than Qwen, of the size of the 14B reader, fits the card without
quantisation and can be downloaded without an access request. No answer of it was seen before the choice. It was
not run on any prompt of this study before this file was committed, so its first run is the experiment itself.

## Design

The protocol of `p62` with the original system message: the 6 285 HotpotQA questions, the policies fixed 8, 9, 10,
margin(8), margin(10), token prefix(8), prefix(10), at the cuts of `p62`. The cuts are computed from the re-ranker
scores and from the prompt lengths under the Qwen tokenizer, as frozen in `p62_frozen.json` (copied to
`p71_frozen.json`), so that every policy keeps exactly the passages it kept for the other readers. The tokenizer of
Phi-4 is different, so the prompt tokens reported for this reader are its own and the comparison "at comparable
cost" is checked on them (band of 3 percent, as in `p62`). Decoding, batching, machine and software as in `p64`.

Configuration A: bge-reranker-v2-m3. Configuration C (contrast): MiniLM-L6, generated after A.

## Tests

Primary, configuration A, answer F1, paired bootstrap over questions, 10 000 resamples, two-sided, Holm over the two:
margin(8) - fixed 8; margin(8) - token prefix(8).

Reading, fixed now. No direction is predicted. Positive with Holm p < 0.05: the advantage holds for this reader, and
the reversal is specific to the 14B Qwen reader among the three. Negative with Holm p < 0.05: two of three readers
are against the threshold at this budget. Interval including zero: not shown for this reader. In every case the
paper reports the three readers side by side and does not present one of them as the typical case.

Secondary, descriptive: the same in C; m = 10; exact match; mean passages and tokens; the share of answers that are
exactly "yes" or "no" under each policy; the difference between the effect with this reader and with the 7B reader,
paired by question.

## Gates

- The (question, depth) pairs generated are exactly those of `p62` for the same re-ranker.
- This file, `p71_frozen.json` and `p71_third_reader.py` are committed before the first answer exists.

## Incomplete runs

As in `p62`. If the model cannot be loaded or run on the machine, nothing is reported for it and this is stated.
