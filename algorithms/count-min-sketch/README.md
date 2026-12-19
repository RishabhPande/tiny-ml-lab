# Day 60: Count-Min Sketch

## Idea

A count-min sketch counts a stream without a counter per
item. A small table of counters, a few rows deep, stands in
for the whole stream: updating an item adds one to the
counter its hash picks in every row, and estimating an item
reads the smallest of its counters back. That minimum can
only sit at or above the true count, since collisions with
other items push counters up and nothing pushes them down.
Here a stream of 5100 events over 1010 distinct items is
counted in 10000 counters, with the worst overcount in the
whole stream no more than a few counts.

## Run

```bash
python algorithms/count-min-sketch/impl.py
pytest algorithms/count-min-sketch/test_count-min-sketch.py
```

## Break it

`test_breaks` feeds the same stream to a sketch only 8
columns wide. Every counter ends up shared by hundreds of
items, so an item that appeared once reads back with a
count above a hundred, an item that never appeared reads
back above a hundred too, and the hunt for heavy hitters
at a threshold of 200 returns hundreds of items instead
of the ten that earned it. Nothing is ever undercounted,
which is the trap: a sketch that only errs upward gives
no warning that its numbers stopped meaning anything.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/count-min-sketch/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
