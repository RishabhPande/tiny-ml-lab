# Day 61: HyperLogLog

## Idea

HyperLogLog counts distinct items in a stream without
storing any of them. Each item is hashed, the first bits
of the hash pick one register out of a small array, and
the register keeps only the longest run of leading zeros
seen in the rest of the hash. Long runs are rare, so one
is proof many distinct items passed by, and a scaled
harmonic mean over the registers turns the runs back
into a count. Here 1024 registers count a stream of
12000 events over exactly 10000 distinct items to within
a few percent, and repeats change the estimate not at all.

## Run

```bash
python algorithms/hyperloglog/impl.py
pytest algorithms/hyperloglog/test_hyperloglog.py
```

## Break it

`test_breaks` counts 1000 distinct items with only 16
registers. The standard error alone is about a quarter
of the count at that size, and the harmonic mean is
built from just 16 runs, so the estimate comes back
near 683, almost a third low, while the 1024 register
sketch counts the same items to within a couple of
percent. The sketch returns a plain number either way,
with no warning: only the register count says how much
that number can be trusted.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/hyperloglog/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
