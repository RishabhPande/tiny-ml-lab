# Day 65: Local Outlier Factor

## Idea

Local Outlier Factor scores each point against its k
nearest neighbours only. A point's local reachability
density is roughly one over the average distance at
which its neighbours can be reached, and its score is
the neighbours' densities divided by its own. Sitting
like your neighbours scores near 1; sitting in a
sparser patch than them scores above 1. On synthetic
data a lone point at (8, 8), far from a tight blob at
the origin, scores 36.6 at k equal to 5, while the
typical blob point scores about 1.04.

## Run

```bash
python algorithms/local-outlier-factor/impl.py
pytest algorithms/local-outlier-factor/test_local-outlier-factor.py
```

## Break it

`test_breaks` adds a tight group of 8 points around
(6, -6), just as far from the blob as the lone point.
Every member's nearest neighbours are its partners,
at the usual tight distance, so the group scores
1.009 on average, max 1.080, right in the blob's own
range. The score is local by design, and a group that
moves together brings its own neighbourhood with it,
so a coordinated cluster far from everything else
reads as normal.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/local-outlier-factor/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
