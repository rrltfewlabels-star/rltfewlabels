# p65: a second learned truncation model, AttnCut adapted to score inputs (pre-specification)

Written on 10 Dec 2026, about 20:45, before any test query was scored with this model. Seen before writing: one
smoke run (HotpotQA, MiniLM-L6, n = 100, seed 0, first cross-validation fold), which printed the training loss and
the F1 on the 20 validation queries of that fold for the three learning rates; it used no test query. It showed
that the model trains in about 27 seconds per run and that validation F1 is highest at the early checkpoints.

## Why

The comparison with a learned model uses one model, Choppy (2020). A reviewer can ask whether the result (a
one-parameter rule ahead with ten labelled queries, a learned model close at about one hundred) is specific to it.

## Model

AttnCut (Wu et al., AAAI 2021; sections Our Approach, Model Training and Inference and Implementation Details read
in `pakdd/papers/texto_completo/wu2021_attncut.txt`), written from that description and from the public
re-implementation of Meng et al. (`github.com/ChuanMeng/RLT4Reranking`, files `models/attncut.py`, `losses.py`,
`main.py`); no code is copied. Two-layer bidirectional LSTM with 128 units per direction, one Transformer encoder
layer of size 256 with four heads, a linear layer and a softmax over the 200 positions, dropout 0.1. Training
with the reward-augmented likelihood of the paper: the target is the softmax of the F1 of every cut divided by
tau = 0.95. The cut is the position with the highest probability.

Deviation, stated in the paper wherever the model is named: the original inputs are the retrieval score and
document statistics (length, number of unique tokens, similarity to neighbouring documents). Here the model
receives the four score-derived inputs given to Choppy in `p51` (score, gap to the next, drop from the top, local
spread). The model is called "AttnCut adapted to score inputs" and the conclusion is limited to that adaptation.

## Protocol

That of `p59`, unchanged: five collections (HotpotQA, Natural Questions, FEVER, Quora, CQADupStack-tex), n = 10,
30, 100 and 300 labelled queries, five training sets per n (seeds 0 to 4), 1 000 held-out test queries, re-rankers
MiniLM-L6 and bge-reranker-v2-m3. The learning rate and the epoch are chosen on five folds of the n labelled
queries, the model is retrained on all n and evaluated on the test queries.

Grid: learning rate in {1e-3, 1e-4, 3e-5} (the last is the value of the paper; the first two are those of `p59`),
epoch in {25, 50, 100, 200, 300}, mini-batch of 20 (the value of the paper for its smaller collection), Adam.
Ties in validation go to the earlier epoch and then to the smaller learning rate, as in `p59`.

## What is reported

Percent of the oracle F1 per collection and n and the macro-average over the five collections, for fixed depth,
margin, range, Choppy with the cross-validated recipe (`p59`) and AttnCut adapted with the cross-validated recipe;
also AttnCut with the recipe of the paper (3e-5, 300 epochs) without selection.

Pre-specified summary, as in `p59`, per re-ranker: the macro-average difference between AttnCut (cross-validated)
and the margin rule at each n, and the smallest n at which AttnCut reaches the margin rule fitted with ten
queries. These are differences of means over collections and training sets; no test of equivalence is made and
the text does not say that a model "matches" a rule on the strength of close means.

Written expectation: below the margin rule at n = 10 and 30, close to it at 100 and 300, as Choppy.

## Gate

For every cell the fixed depth and the margin rule computed by this script must equal the values stored by `p59`
(same training sets and test queries). The report prints the number of cells that agree; any disagreement stops
the analysis.

## Order and incomplete runs

MiniLM-L6 first, then bge-reranker-v2-m3. A re-ranker is reported only when its 100 cells exist.
