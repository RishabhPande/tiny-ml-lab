"""Count-min sketch: counting a whole stream in a small
table, where every estimate can only err on the high side

Counting how often each item appears in a stream usually
means one counter per item, and a busy stream can carry
more distinct items than memory. A count-min sketch keeps
a small table instead: a few rows of counters, each row
with its own hash. Updating an item adds one to the counter
its hash picks in every row. Asking about an item reads
those same counters back and reports the smallest of them.
The smallest is the honest one to report, because a counter
can only have been raised by the item itself or by other
items that happened to land on it, never lowered, so no
estimate ever falls below the true count. Collisions push
estimates up, and taking the minimum over several rows
keeps all but the luckiest collisions out of the answer.
Sized with room to spare, the sketch here follows a stream
of 5100 events over 1010 distinct items and lands within a
count or two of the truth everywhere, while storing 10000
counters instead of a counter per item the stream might
ever invent. The break is what happens when the table has
almost no room at all. Shrink it to eight columns and every
counter is shared by hundreds of items. An item that
appeared once reads back with a count above a hundred, an
item that never appeared at all reads back above a hundred
too, and a hunt for heavy hitters that should find ten
items finds hundreds. The sketch never undercounts. Crammed
into too few columns, it just believes everything is heavy
(numpy only).
Run: python algorithms/count-min-sketch/impl.py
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


class CountMinSketch:
    """A count-min sketch over integer items.

    The table has depth rows and width columns. Each row
    hashes an item to its own column, by mixing the item
    with a different constant per row before the hash, so
    the rows disagree about which items share a counter.
    An estimate is the minimum of the item's counters, one
    per row: collisions in one row are usually undone by a
    cleaner counter in another.
    """

    def __init__(self, width=2000, depth=5):
        if int(width) <= 0:
            raise ValueError("width must be positive")
        if int(depth) <= 0:
            raise ValueError("depth must be positive")
        self.width = int(width)
        self.depth = int(depth)
        self.table = np.zeros((self.depth, self.width),
                              dtype=np.int64)
        self.total = 0

    def _column(self, row, item):
        mixed = (int(item) ^ (row * 0x9E3779B97F4A7C15)) & _MASK64
        return _splitmix64(mixed) % self.width

    def update(self, item, count=1):
        """Add count to the counters for one item."""
        if int(count) <= 0:
            raise ValueError("count must be positive")
        for row in range(self.depth):
            self.table[row, self._column(row, item)] += int(count)
        self.total += int(count)

    def update_all(self, items):
        """Update with every item in an iterable, in order."""
        for item in items:
            self.update(item)

    def estimate(self, item):
        """Return the estimated count of one item.

        The minimum of the item's counters, one per row.
        The true count raised every one of those counters,
        so the estimate can never fall below the truth. It
        can sit above it, by however much colliding items
        added to the least shared of the counters.
        """
        return int(min(self.table[row, self._column(row, item)]
                       for row in range(self.depth)))

    def heavy_hitters(self, candidates, threshold):
        """Return the candidates whose estimate clears a bar.

        Sorted, as given. A candidate can clear the bar on
        borrowed counts alone if its counters are shared
        with genuinely heavy items, which is the failure
        the break-it test is built on.
        """
        return sorted(item for item in candidates
                      if self.estimate(item) >= threshold)


def make_stream():
    """Return a synthetic stream and its true counts.

    Ten heavy items appear 500, 480, down to 320 times
    each, and 1000 light items appear once each, for 5100
    events over 1010 distinct items. The order is shuffled
    with a fixed seed so the stream reads like a stream,
    not like a sorted list of blocks.
    """
    rng = np.random.default_rng(0)
    stream = []
    truth = {}
    for item in range(10):
        n = 500 - 20 * item
        stream.extend([item] * n)
        truth[item] = n
    for item in range(10, 1010):
        stream.append(item)
        truth[item] = 1
    order = rng.permutation(len(stream))
    return [stream[i] for i in order], truth


if __name__ == "__main__":
    stream, truth = make_stream()
    print("Synthetic data: 5100 events, 1010 distinct items")
    print("10 heavy items (320 to 500 each), 1000 items seen once")

    sketch = CountMinSketch(width=2000, depth=5)
    sketch.update_all(stream)
    errors = [sketch.estimate(item) - count
              for item, count in truth.items()]
    print("sketch: 5 rows, 2000 columns, 10000 counters")
    print(f"largest overcount anywhere: {max(errors)}")
    print(f"heaviest item: true {truth[0]}, "
          f"estimated {sketch.estimate(0)}")
    print(f"an item seen once: estimated "
          f"{sketch.estimate(500)}")
    print(f"an item never seen: estimated "
          f"{sketch.estimate(99999)}")
    print(f"heavy hitters at 200: "
          f"{sketch.heavy_hitters(range(1010), 200)}")
    print("room to spare buys counts within a whisker of")
    print("the truth, and the truth is never undercounted")

    tiny = CountMinSketch(width=8, depth=3)
    tiny.update_all(stream)
    light = [tiny.estimate(item) for item in range(10, 1010)]
    print("\nThe same stream in a sketch 8 columns wide")
    print(f"smallest estimate for an item seen once: {min(light)}")
    print(f"an item never seen: estimated "
          f"{tiny.estimate(99999)}")
    print(f"heavy hitters at 200: "
          f"{len(tiny.heavy_hitters(range(1010), 200))} items")
    print("with almost nowhere for counts to hide, every")
    print("counter is shared by hundreds of items, and the")
    print("sketch believes everything is heavy")
