"""Bloom filter: a bit array that answers set membership
with no false negatives and a few false positives

Checking whether an item is in a set usually means storing
the set. A Bloom filter stores almost nothing instead: a
short array of bits, all zero at the start, and a handful
of hash functions. Adding an item sets the bits its hashes
point at. Asking about an item checks those same bits. If
any one of them is zero, the item was definitely never
added, because adding it would have set that bit. If they
are all one, the item is probably in the set, but probably
is doing real work in that sentence: other items may have
set those bits between them, so the filter can say yes to
an item it never saw. That false positive is the price of
the tiny memory, and its rate is a simple bargain between
the size of the bit array, the number of hashes, and how
many items get added. Sized with room to spare, the filter
here answers a thousand unseen items with a false positive
rate under one percent while storing 200 items in 256
bytes. The break is what happens when the bargain is
ignored. Keep adding items to a filter that is far too
small and the bits fill up. At 32 bits for 200 items every
single bit is set, every question gets the answer yes, and
the filter has quietly stopped filtering anything at all.
It never misses a member. It just believes everyone is
one (numpy only).
Run: python algorithms/bloom-filter/impl.py
"""

import numpy as np

_MASK64 = (1 << 64) - 1


def _splitmix64(x):
    """Return a well mixed 64-bit hash of the integer x.

    SplitMix64 is a fixed arithmetic mix, so the same item
    hashes to the same value on every run and every machine,
    with no seed and no dependence on Python's salted hash.
    """
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def _hash_pair(item):
    """Return two independent looking hashes of one item."""
    h1 = _splitmix64(item)
    h2 = _splitmix64(h1 ^ 0xD1B54A32D192ED03)
    return h1, h2


class BloomFilter:
    """A Bloom filter over integer items.

    n_bits is the size of the bit array and n_hashes the
    number of bit positions each item touches, spread by
    double hashing: the positions are h1 + i * h2 modulo
    n_bits, which behaves like n_hashes fresh hash functions
    while only ever computing two.
    """

    def __init__(self, n_bits=2048, n_hashes=7):
        if int(n_bits) <= 0:
            raise ValueError("n_bits must be positive")
        if int(n_hashes) <= 0:
            raise ValueError("n_hashes must be positive")
        self.n_bits = int(n_bits)
        self.n_hashes = int(n_hashes)
        self.bits = np.zeros(self.n_bits, dtype=np.uint8)
        self.n_added = 0

    def _indices(self, item):
        h1, h2 = _hash_pair(item)
        if self.n_bits == 1:
            step = 0
        else:
            step = 1 + (h2 % (self.n_bits - 1))
        base = h1 % self.n_bits
        return [(base + i * step) % self.n_bits
                for i in range(self.n_hashes)]

    def add(self, item):
        """Add one integer item, setting its bits."""
        for idx in self._indices(item):
            self.bits[idx] = 1
        self.n_added += 1

    def add_all(self, items):
        """Add every item in an iterable, in order."""
        for item in items:
            self.add(item)

    def __contains__(self, item):
        return all(self.bits[idx] for idx in self._indices(item))

    def might_contain(self, item):
        """Return True if the item may be in the set.

        False is certain: the item was never added. True is
        only probable, because other items may have set all
        of this item's bits between them.
        """
        return item in self

    def fill_fraction(self):
        """Return the share of bits that are set."""
        return float(np.mean(self.bits))

    def expected_false_positive_rate(self):
        """Return the textbook false positive rate so far.

        After n items, k hashes and m bits, a given bit is
        still zero with probability about exp(-k n / m), so
        all k bits of an unseen item are set with probability
        (1 - exp(-k n / m)) ** k.
        """
        if self.n_added == 0:
            return 0.0
        p_bit_set = 1.0 - np.exp(
            -self.n_hashes * self.n_added / self.n_bits)
        return float(p_bit_set ** self.n_hashes)


def false_positive_rate(bloom, unseen):
    """Return the share of unseen items the filter says yes to.

    Every item in unseen must really be absent from the set
    the filter was fed, so each yes it gets is a genuine
    false positive, counted against the total asked about.
    """
    unseen = list(unseen)
    if not unseen:
        raise ValueError("unseen must be non-empty")
    hits = sum(1 for item in unseen if bloom.might_contain(item))
    return hits / len(unseen)


if __name__ == "__main__":
    members = list(range(200))
    unseen = list(range(200, 1200))

    bloom = BloomFilter(n_bits=2048, n_hashes=7)
    bloom.add_all(members)
    missed = sum(1 for item in members if not bloom.might_contain(item))
    rate = false_positive_rate(bloom, unseen)
    print("Synthetic data: 200 member IDs, 1000 unseen IDs")
    print("filter: 2048 bits, 7 hashes, 256 bytes for 200 items")
    print(f"members missed: {missed} of 200 (false negatives "
          "cannot happen)")
    print(f"bits set: {bloom.fill_fraction():.3f}")
    print(f"false positive rate on unseen IDs: {rate:.3f}")
    print(f"textbook estimate: "
          f"{bloom.expected_false_positive_rate():.3f}")
    print("room to spare buys a filter that almost never")
    print("cries wolf, and never loses a real member")

    tiny = BloomFilter(n_bits=32, n_hashes=7)
    tiny.add_all(members)
    rate = false_positive_rate(tiny, unseen)
    print("\nThe same 200 items in a 32-bit filter")
    print(f"bits set: {tiny.fill_fraction():.3f}")
    print(f"false positive rate on unseen IDs: {rate:.3f}")
    print("once every bit is set, every question gets the")
    print("answer yes, member or not, and the filter has")
    print("stopped filtering anything at all")
