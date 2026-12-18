# Day 59: Bloom Filter

## Idea

A Bloom filter answers set membership without storing the
set. Adding an item sets the handful of bits its hashes
point at in a short bit array. Asking about an item checks
those bits: any zero means the item was definitely never
added, and all ones means it probably was, with a false
positive rate set by the array size, the number of hashes,
and how many items went in. Here 200 items live in 256
bytes and a thousand unseen items draw a false positive
rate under one percent, with no false negatives at all.

## Run

```bash
python algorithms/bloom-filter/impl.py
pytest algorithms/bloom-filter/test_bloom-filter.py
```

## Break it

`test_breaks` puts the same 200 items into a 32-bit filter.
Every bit ends up set, so the filter says yes to every
unseen item it is asked about: the false positive rate is
exactly 1.0, against under two percent for the roomy
filter on the same data. The members are still all found,
which is the trap. A saturated filter keeps its one
advertised guarantee and filters nothing at all.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/bloom-filter/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
