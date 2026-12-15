# p59: Choppy with its training recipe chosen inside the labelled queries (pre-specification)

Written on 2 Dec 2026 before any model of this experiment was trained. Already seen: `p51` (Choppy trained for 300
epochs at learning rate 1e-3, and the best of five checkpoints chosen on the test queries), part of `p52` (the same
on a second re-ranker) and `p60` (the epoch chosen on other collections: shorter training helps, the margin rule
fitted with ten queries stays 4.4 points of the oracle above Choppy at n = 10 on the macro-average with MiniLM-L6,
1.1 at n = 30 and 0.5 at n = 100).

## Question

`p51` fixes the recipe of the learned model, and its favourable variant chooses the epoch on the test queries. An
external review asked for a comparison in which the recipe is chosen with data that a user would have. Does the
comparison of `p51` change when the epoch and the learning rate are chosen by cross-validation inside the n
labelled queries, so that the learned model and the rules use exactly the same labels?

## Protocol

Everything of `p51` is kept: the five collections, the 1 000 test queries per collection, the training sets
(seeds 0 to 4), the architecture and loss of Choppy (replication artifact, `choppy_cutoff_n18.py`), Adam, inputs
standardised with the statistics of the queries trained on, the score-shape input (score, gap to the next, drop
from the top, local spread), full batch up to 256 queries. Sizes n = 10, 30, 100, 300. Re-rankers MiniLM-L6 first,
then bge-reranker-v2-m3.

New: the n labelled queries are split into five folds (a permutation with the seed of the training set). For each
learning rate in {1e-3, 1e-4} and each fold, Choppy is trained on the other four folds and its F1 on the held-out
fold is recorded at epochs 25, 50, 100, 200 and 300. The recipe with the highest mean F1 over the five folds is
chosen; ties go to the fewer epochs and then to 1e-3. Choppy is then trained on the n queries with the chosen
learning rate and evaluated once on the test queries at the chosen epoch. No test query takes part in any choice.

Gate before the long run: with learning rate 1e-3 and 300 epochs the training on the n queries must reproduce the
value of `choppy-shape` stored by `p51` for the same collection, n and seed.

## What is reported

Percent of the oracle F1 on the test queries, mean over the five training sets, per collection and n and on the
macro-average: fixed depth, margin and range fitted on the same n queries; Choppy with the fixed recipe of `p51`;
Choppy with the recipe chosen by cross-validation; the margin rule fitted with ten queries. Summary fixed now: the
smallest n at which Choppy with the chosen recipe reaches the margin rule fitted with ten queries, per collection
and on the macro-average, and the difference between Choppy with the chosen recipe and the margin rule at each n.
Descriptive: no significance test decides a claim. Whatever the table shows is reported, including the case in
which the learned model reaches or overtakes the rules with few queries.
