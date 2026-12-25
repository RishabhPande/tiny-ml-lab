# Day 66: Apriori

## Idea

Apriori finds the item sets that turn up again and
again in a pile of transactions, and rules of the form
"baskets with A usually also have B". It climbs level
by level, singles, then pairs, then triples, and uses
downward closure to prune: a set with an infrequent
subset cannot be frequent, so it is dropped without
being counted. On synthetic shopping baskets it finds
the planted bread and butter pair at support 0.521,
with a confidence 1.0 rule each way, and its full
output matches a brute force count of every subset.

## Run

```bash
python algorithms/apriori/impl.py
pytest algorithms/apriori/test_apriori.py
```

## Break it

`test_breaks` plants caviar and champagne in exactly
6 of the 240 baskets, always together and never apart,
so the rule between them has confidence 1.0. Their
support is 0.025, so at a minimum support of 0.10 the
single items are pruned at level one and the pair is
never even counted: no frequent itemset and no rule
names either item. Lower the threshold to 0.02 and the
pair appears at once. Apriori weighs how often items
turn up, never how sure a rule is, so a perfect rule
about rare things is invisible to it.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/apriori/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
