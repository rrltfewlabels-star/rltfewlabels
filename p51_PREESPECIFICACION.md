# p51: how many labelled queries does a learned truncation model need? (pre-specification)

Written on 2 Dec 2026, shortly after midnight, before any model of this experiment was trained.
Already seen: Choppy trained on the 95 TREC DL queries and evaluated there (`p17`) and transferred
without target labels to the 37 collections (`p44`); the few-label rules on every collection (`p30`).
Never done: training Choppy on labelled queries of the target collection outside TREC DL.

## Question

The confirmations compare rules that need ten labelled queries. The learned models were compared
only on TREC DL, with 95 queries. How does a learned truncation model behave as the number of
labelled queries of the target collection grows, and where does it reach the simple rules?

## Data

The five collections of the three confirmation sets with at least 2 900 queries that have a relevant
passage among the 200 candidates: HotpotQA, Natural Questions, FEVER, Quora and CQADupStack-tex.
Re-ranker MiniLM-L6, deterministic scores, relevance grade >= 1, F1 with R = relevant passages among
the 200 candidates, as everywhere else.

## Protocol

Per collection, 1 000 test queries are fixed (permutation with seed 0); the remaining queries are the
training pool. Training sizes n = 10, 30, 100, 300, 1 000, and 3 000 where the pool has them. For each
n, five training sets (seeds 0..4, the first n queries of a permutation of the pool).

On each training set:

- fixed depth, margin and range thresholds fitted for the best mean F1 (exact search up to n = 100,
  a grid of 1 500 quantiles above);
- Choppy with the original architecture and loss of the replication artifact (`choppy_cutoff_n18.py`),
  with two inputs: the score alone (Choppy-D) and score, gap to the next score, drop from the top and
  local spread (Choppy-shape, the best learned variant on TREC DL in `p17`). Adam, learning rate 1e-3,
  300 epochs, inputs standardised with the training statistics, as in `p17` and `p44`; full batch up to
  256 queries, mini-batches of 256 above.

Because 300 epochs without a validation set may hurt a learned model at small n, a second number is
reported for Choppy that is favourable to it: the best test F1 among the checkpoints at 25, 50, 100,
200 and 300 epochs. It uses the test queries to choose the epoch and is an upper bound, not a method.

## What is reported

Percent of the oracle F1 on the test queries, mean over the five training sets, for every method, n
and collection, and the macro-average over the five collections. Two summaries are fixed now:

1. the smallest n at which Choppy-shape (300 epochs) reaches the margin rule fitted with 10 queries,
   per collection and on the macro-average ("never" if it does not up to the largest n);
2. the same for the upper-bound version of Choppy.

The experiment is descriptive: no significance test decides a claim. Whatever the curve shows is
reported, including the case in which the learned model overtakes the rules with few queries.
