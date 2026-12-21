# Day 62: MinHash

## Idea

MinHash guesses how much two sets overlap without storing
either set. Each item is run through many hash functions,
and for each one the set keeps only the smallest hash value
it saw. That minimum is just as likely to come from any item
in the union of two sets, so the two minima agree with
probability exactly equal to the Jaccard similarity, the
overlap over the union. The fraction of signature entries
that agree is the estimate. Here 256 hashes read the
similarity of two 1000 item sets that share 500 items to
well under a point, identical sets read back as exactly
one, and repeats change the signature not at all.

## Run

```bash
python algorithms/minhash/impl.py
pytest algorithms/minhash/test_minhash.py
```

## Break it

`test_breaks` compares two sets that share only 100 items
out of a union of 1900, a true similarity of about 0.053,
with a signature of just 4 hashes. Four entries can only
give a multiple of a quarter, and one minimum happens to
land in the overlap, so the estimate comes back 0.25, near
five times the truth, while the 256 hash signature reads
the same pair at 0.047. The sketch returns a plain number
either way, with no warning: only the signature length says
how much that number can be trusted.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/minhash/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
