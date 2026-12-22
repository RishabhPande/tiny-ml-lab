# Day 63: Reservoir Sampling

## Idea

Reservoir sampling keeps a uniform sample of a stream
whose length you do not know until it ends. The first k
items fill the reservoir. After that, the item in
position i is kept with probability k over i plus 1: draw
a whole number from 0 to i, and if it lands under k it
replaces the reservoir entry with that index. That gives
every item the stream ever carries the same chance of
being in the sample at the end, in one pass, storing
only k items. Here a reservoir of 1000 tracks the mean
and the mix of a 10000 item stream, and reads the share
of a rare kind that makes up 1 percent of the stream
back at 0.009 against a true 0.010.

## Run

```bash
python algorithms/reservoir-sampling/impl.py
pytest algorithms/reservoir-sampling/test_reservoir-sampling.py
```

## Break it

`test_breaks` runs a reservoir of just 10 slots over the
same stream. The draw is just as fair, item by item, but
10 draws in total can all land on the common kind, and
on the fixed seed they do: the sample holds zero of the
100 rare items and puts the rare share at exactly zero,
so a kind that is 1 percent of the stream reads back as
not existing at all. Only the reservoir size says how
small a slice the sample can be trusted to see.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/reservoir-sampling/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
