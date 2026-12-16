# Day 57: Matrix Factorization

## Idea

Matrix factorization fills in a mostly blank ratings grid by
giving every user and every item a short factor vector, with a
rating guessed as the dot product of the two. This version
learns the factors by alternating least squares: fix the item
factors and each user factor is a small ridge regression on
the items that user rated, then fix the user factors and
solve for the items, and repeat. On the synthetic data, built
from a true rank 3 product plus a little noise, held-out
ratings for ordinary users come back with an RMSE near 0.06.

## Run

```bash
python algorithms/matrix-factorization/impl.py
pytest algorithms/matrix-factorization/test_matrix-factorization.py
```

## Break it

`test_breaks` hides every rating from user 0, the cold start
case. With no rows in their regression, the ridge penalty
stands alone against a right hand side of zero, the factor
solves to exactly zero, and every item gets the same
prediction, 0, whether the user would have loved it or hated
it. That user's RMSE is about ten times the warm users'
error. More sweeps cannot fix it: there is no data about
that user to learn from.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/matrix-factorization/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
