"""Reservoir Sampling: a uniform sample of a stream
whose length you do not know in advance

A stream can be too long to store, and you may not know
how long it is until it ends, so you cannot wait and pick
evenly spaced items, and you cannot go back for a second
pass. A reservoir keeps a fixed size sample as the items
flow past. The first k items fill the reservoir. After
that, the item in position i (counting from 0) is kept
with probability k over i plus 1: draw a whole number
from 0 to i, and if it lands under k it replaces the
reservoir entry with that index, otherwise the item is
dropped. That rule gives every item the stream ever
carries the same chance, k over the final length, of
being in the sample when the stream ends, and the code
below proves the size and the rough mix on a stream of
10000 items. The break is what a small reservoir does to
a rare slice of the stream. One percent of the items
here are a rare kind, the last 100 items. A reservoir of
1000 finds 9 of them and reads the share back near the
truth. A reservoir of 10 finds none at all, so a sample
that is a perfectly fair draw still reports that the
rare kind does not exist. Fairness is per item, not per
kind: a kind with few items gets few chances, and a tiny
sample can spend all of them on the common kind (numpy
only).
Run: python algorithms/reservoir-sampling/impl.py
"""

import numpy as np


class ReservoirSampler:
    """A fixed size uniform sample of a stream, in one pass.

    The sampler holds k slots. It counts every item it
    sees, fills the slots with the first k items, and for
    each later item draws the replacement index described
    in the module text above. The random draws come from
    a fixed seed, so two samplers built with the same
    arguments keep the same items from the same stream.
    """

    def __init__(self, k=100, seed=42):
        if int(k) < 1:
            raise ValueError("k must be at least 1")
        self.k = int(k)
        self.rng = np.random.default_rng(seed)
        self.reservoir = []
        self.seen = 0

    def add(self, item):
        """Offer one item to the sample, in stream order."""
        index = self.seen
        self.seen += 1
        if len(self.reservoir) < self.k:
            self.reservoir.append(item)
            return
        j = int(self.rng.integers(0, index + 1))
        if j < self.k:
            self.reservoir[j] = item

    def add_all(self, items):
        """Offer every item in an iterable, in order."""
        for item in items:
            self.add(item)

    def sample(self):
        """Return the current reservoir as a list."""
        return list(self.reservoir)


def make_stream():
    """Return the synthetic stream and its rare slice.

    The stream is the 10000 items from 0 to 9999, in
    order, so the hand count is easy: the mean item is
    4999.5 and half the items are even. The last 100
    items, 9900 to 9999, stand in for a rare kind that
    makes up exactly 1 percent of the stream. Nothing is
    downloaded and the stream is a plain range.
    """
    return list(range(10000))


if __name__ == "__main__":
    stream = make_stream()
    print("Synthetic data: a stream of 10000 items, 0 to 9999")
    print("the last 100 items are a rare kind, 1 percent")

    big = ReservoirSampler(k=1000)
    big.add_all(stream)
    sample = big.sample()
    rare = sum(1 for x in sample if x >= 9900)
    print("reservoir: 1000 slots, one pass, length unknown")
    print(f"items seen: {big.seen}, items kept: {len(sample)}")
    print(f"sample mean: {float(np.mean(sample)):.1f} "
          f"against the true 4999.5")
    print(f"rare kind found: {rare} of 1000 kept, "
          f"a share of {rare / len(sample):.3f} against 0.010")

    tiny = ReservoirSampler(k=10)
    tiny.add_all(stream)
    tiny_sample = tiny.sample()
    tiny_rare = sum(1 for x in tiny_sample if x >= 9900)
    print("\nreservoir: 10 slots, same stream, same rule")
    print(f"rare kind found: {tiny_rare} of 10 kept")
    print("the draw is just as fair, item by item, but a")
    print("1 percent kind can spend all 10 of its chances")
    print("on the common kind and vanish from the sample")
