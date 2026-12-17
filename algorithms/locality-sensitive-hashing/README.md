# Day 58: Locality-Sensitive Hashing

## Idea

Locality-sensitive hashing finds near neighbors without
comparing a query with every point in the set. Each table
hashes a point by the signs of its dot products with a few
random hyperplanes, one bit per plane, so points with a
small angle between them usually land in the same bucket
and far points almost never do. A query gathers the points
that share one of its buckets across several tables and
ranks only those by exact cosine similarity. On the
synthetic clusters here, 8 tables of 5 bits each recover
the true nearest neighbor for nearly every query while
comparing each query with a small slice of the 240 points.

## Run

```bash
python algorithms/locality-sensitive-hashing/impl.py
pytest algorithms/locality-sensitive-hashing/test_locality-sensitive-hashing.py
```

## Break it

`test_breaks` builds one table with 20 bits instead. Every
extra bit is one more plane a close pair can straddle, so a
neighbor at cosine above 0.9 shares the bucket with probability
a few percent. The buckets shatter, most queries find no
candidate at all, and recall collapses from above 0.9 to
near zero. More bits made the hash more specific and the
search much worse.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/locality-sensitive-hashing/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
