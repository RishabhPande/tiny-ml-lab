"""HyperLogLog: counting how many distinct items a stream
carries, in a handful of small registers

Counting distinct items exactly means remembering every
item seen, and a busy stream can carry more distinct items
than memory. HyperLogLog remembers almost nothing instead.
Each item is hashed to 64 bits. The first few bits pick one
register out of a small array, and the register keeps only
one number: the longest run of leading zeros seen in the
rest of the hash, plus one. A long run is rare, so seeing
one is proof that many distinct items must have passed by.
Averaging the registers with a harmonic mean, which keeps
one lucky register from shouting down the rest, turns those
runs back into a count of distinct items, good to a few
percent with a thousand registers, each holding a number
no bigger than 64. Repeats change nothing, because a repeat
brings the same hash, the same register, and the same run
it brought the first time. The break is what happens with
almost no registers at all. Shrink the array to 16 and the
standard error alone is about a quarter of the count, and
the harmonic mean is built from just 16 runs, so a few
lucky or unlucky hashes swing the whole answer. The sketch
never stored a single item. Starved of registers, it has
almost nothing left to average, and a guess is all it can
give. Count
1000 distinct items with those same 16 registers and the
estimate here comes back near 683, almost a third low,
while the 1024 register sketch counts the same 1000 items
to within a couple of percent (numpy only).
Run: python algorithms/hyperloglog/impl.py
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


def _alpha(m):
    """Return the HyperLogLog bias constant for m registers."""
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


class HyperLogLog:
    """A HyperLogLog sketch over integer items.

    The first b bits of an item's hash pick its register,
    so there are 2 ** b registers. The register keeps the
    largest value of rho it has seen, where rho is the
    position of the first 1 bit in the rest of the hash,
    counting from one. The estimate is a scaled harmonic
    mean of 2 ** -register over all registers, with a
    small range correction that counts empty registers
    directly when the raw estimate is low.
    """

    def __init__(self, b=10):
        if int(b) < 4 or int(b) > 16:
            raise ValueError("b must be between 4 and 16")
        self.b = int(b)
        self.m = 1 << self.b
        self.registers = np.zeros(self.m, dtype=np.int64)

    def add(self, item):
        """Add one item. Adding it again changes nothing."""
        h = _splitmix64(item)
        index = h >> (64 - self.b)
        rest = (h << self.b) & _MASK64
        if rest == 0:
            rho = 64 - self.b + 1
        else:
            rho = 64 - rest.bit_length() + 1
        if rho > int(self.registers[index]):
            self.registers[index] = rho

    def add_all(self, items):
        """Add every item in an iterable, in order."""
        for item in items:
            self.add(item)

    def estimate(self):
        """Return the estimated number of distinct items.

        The raw estimate is alpha times m squared over the
        sum of 2 ** -register. When it is at most two and a
        half times m and some registers are still zero, the
        small range correction replaces it with m times the
        log of m over the number of empty registers, which
        is far steadier when only a few items have arrived.
        """
        m = float(self.m)
        total = float(np.sum(np.power(2.0, -self.registers.astype(float))))
        raw = _alpha(self.m) * m * m / total
        zeros = int(np.sum(self.registers == 0))
        if raw <= 2.5 * m and zeros > 0:
            return m * float(np.log(m / zeros))
        return raw


def make_stream():
    """Return a synthetic stream and its distinct count.

    Items 0 to 9999 each appear once, and the first 2000
    appear a second time, for 12000 events over exactly
    10000 distinct items. The order is shuffled with a
    fixed seed so the stream reads like a stream, not like
    a sorted list of blocks. Repeats are part of the point:
    an exact counter has to shrug them off, and so does
    the sketch.
    """
    rng = np.random.default_rng(0)
    stream = list(range(10000)) + list(range(2000))
    order = rng.permutation(len(stream))
    return [stream[i] for i in order], 10000


if __name__ == "__main__":
    stream, distinct = make_stream()
    print("Synthetic data: 12000 events, 10000 distinct items")
    print("2000 of the items appear twice, the rest once")

    sketch = HyperLogLog(b=10)
    sketch.add_all(stream)
    est = sketch.estimate()
    print("sketch: 1024 registers, each one small integer")
    print(f"true distinct: {distinct}")
    print(f"estimated distinct: {est:.1f}")
    print(f"relative error: {abs(est - distinct) / distinct:.3f}")
    print("a thousand small registers pin 10000 distinct")
    print("items down to a few percent, storing no items")

    tiny = HyperLogLog(b=4)
    tiny.add_all(range(1000))
    est_tiny = tiny.estimate()
    roomy = HyperLogLog(b=10)
    roomy.add_all(range(1000))
    print("\nCounting 1000 distinct items in 16 registers")
    print(f"true distinct: 1000")
    print(f"estimated distinct, 16 registers: {est_tiny:.1f}")
    print(f"relative error: {abs(est_tiny - 1000) / 1000:.3f}")
    print(f"estimated distinct, 1024 registers: "
          f"{roomy.estimate():.1f}")
    print("with only 16 runs to average, a few lucky or")
    print("unlucky hashes swing the whole answer, and the")
    print("estimate lands almost a third from the truth")
