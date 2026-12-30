"""MinHash: guessing how much two sets overlap, from a
short signature of smallest hashes

Comparing two sets exactly means storing both of them,
and the sets a stream carries, like the items one shopper
viewed or the words on one page, can be far too big to
keep side by side. MinHash stores a short signature
instead. Each item is run through many different hash
functions. For each hash function the set keeps only one
number, the smallest hash value any of its items got.
That smallest value is just as likely to come from any
item in the union of the two sets, so the chance that
the two sets share the same smallest value under one
hash function is exactly their Jaccard similarity: the
size of their overlap over the size of their union.
Count how many signature entries agree, divide by the
number of entries, and that fraction estimates the
similarity without storing either set. With 256 hash
functions the estimate here lands within a point or so
of the true similarity. The break is what happens with
almost no hash functions at all. Shrink the signature
to 4 entries and the estimate can only ever be 0, 0.25,
0.5, 0.75 or 1. One lucky or unlucky smallest hash moves
the answer by a full quarter, and a pair of sets that
barely overlap can read back five times more similar
than they are. The sketch never stored a single item.
Starved of hashes, it has almost nothing left to count
agreements over, and a coarse guess is all it can give
(numpy only).
Run: python algorithms/minhash/impl.py
"""

import numpy as np


def _splitmix64(x):
    """Return well mixed 64-bit hashes of an array of ints.

    SplitMix64 is a fixed arithmetic mix, so the same item
    hashes to the same value on every run and every machine,
    with no dependence on Python's salted hash. The input
    is a numpy uint64 array and every step wraps at 64 bits,
    the way the mix is defined.
    """
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


class MinHash:
    """A MinHash signature for a set of integer items.

    The sketch holds num_perm hash functions. Each one is
    a SplitMix64 mix of the item plus a different fixed
    offset, drawn once in the constructor from a fixed
    seed, so two sketches built with the same arguments
    use the same hash functions and can be compared. The
    signature keeps, for each hash function, the smallest
    hash value seen over the whole set.
    """

    def __init__(self, num_perm=256, seed=123):
        if int(num_perm) < 1:
            raise ValueError("num_perm must be at least 1")
        self.num_perm = int(num_perm)
        rng = np.random.default_rng(seed)
        self.offsets = rng.integers(
            0, 2 ** 63, size=self.num_perm, dtype=np.uint64)
        self.signature = np.full(
            self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        self.count = 0

    def add(self, item):
        """Add one item. Adding it again changes nothing."""
        values = _splitmix64(
            np.uint64(int(item)) + self.offsets)
        self.signature = np.minimum(self.signature, values)
        self.count += 1

    def add_all(self, items):
        """Add every item in an iterable, in order."""
        items = list(items)
        if not items:
            return
        arr = np.array(items, dtype=np.uint64)
        hashed = _splitmix64(
            arr[:, None] + self.offsets[None, :])
        self.signature = np.minimum(
            self.signature, hashed.min(axis=0))
        self.count += len(items)

    def jaccard(self, other):
        """Return the estimated Jaccard similarity.

        The estimate is the fraction of signature entries
        that agree. For any one hash function the smallest
        hash over the union is equally likely to come from
        any item in the union, so it lands in the overlap,
        and makes the two minima agree, with probability
        exactly the true similarity. Averaging that coin
        flip over num_perm hash functions gives the estimate.
        Two sketches can only be compared when they were
        built with the same number of hash functions and the
        same seed, so that they share the same hashes.
        """
        if other.num_perm != self.num_perm:
            raise ValueError(
                "signatures need the same number of hashes")
        if not np.array_equal(other.offsets, self.offsets):
            raise ValueError(
                "signatures need the same hash seed")
        if self.count == 0 or other.count == 0:
            raise ValueError("an empty set has no signature")
        return float(np.mean(self.signature == other.signature))


def true_jaccard(a, b):
    """Return the exact Jaccard similarity of two sets."""
    a = set(a)
    b = set(b)
    return len(a & b) / len(a | b)


def make_sets():
    """Return two synthetic sets and their true similarity.

    The first set is items 0 to 999 and the second is items
    500 to 1499. They share the 500 items from 500 to 999,
    and their union is the 1500 items from 0 to 1499, so
    the true Jaccard similarity is 500 over 1500, one third.
    Nothing is downloaded and the sets are plain ranges, so
    the truth can be checked by hand.
    """
    return list(range(1000)), list(range(500, 1500))


if __name__ == "__main__":
    a, b = make_sets()
    truth = true_jaccard(a, b)
    print("Synthetic data: two sets of 1000 items each")
    print("500 items are shared, the union holds 1500 items")
    print(f"true Jaccard similarity: {truth:.3f}")

    sketch_a = MinHash(num_perm=256)
    sketch_a.add_all(a)
    sketch_b = MinHash(num_perm=256)
    sketch_b.add_all(b)
    est = sketch_a.jaccard(sketch_b)
    print("sketch: 256 hash functions, one minimum each")
    print(f"estimated similarity: {est:.3f}")
    print(f"absolute error: {abs(est - truth):.3f}")
    print("256 small numbers, and no set stored, pin the")
    print("overlap down to well under a point")

    low_a_items = list(range(1000))
    low_b_items = list(range(900, 1900))
    low_truth = true_jaccard(low_a_items, low_b_items)
    tiny_a = MinHash(num_perm=4)
    tiny_a.add_all(low_a_items)
    tiny_b = MinHash(num_perm=4)
    tiny_b.add_all(low_b_items)
    roomy_a = MinHash(num_perm=256)
    roomy_a.add_all(low_a_items)
    roomy_b = MinHash(num_perm=256)
    roomy_b.add_all(low_b_items)
    print("\nTwo sets that share only 100 of 1900 union items")
    print(f"true Jaccard similarity: {low_truth:.3f}")
    print(f"estimated similarity, 4 hashes: "
          f"{tiny_a.jaccard(tiny_b):.3f}")
    print(f"estimated similarity, 256 hashes: "
          f"{roomy_a.jaccard(roomy_b):.3f}")
    print("with only 4 entries the estimate can only land")
    print("on a multiple of a quarter, and here it reads")
    print("back near five times the true similarity")
