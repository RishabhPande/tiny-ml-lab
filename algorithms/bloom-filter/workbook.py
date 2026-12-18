"""Bloom filter workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np

_MASK64 = (1 << 64) - 1


def _splitmix64(x):
    """A fixed 64-bit arithmetic mix, same on every run."""
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


class BloomFilter:
    """A Bloom filter over integer items, with TODO bodies."""

    def __init__(self, n_bits=2048, n_hashes=7):
        self.n_bits = int(n_bits)
        self.n_hashes = int(n_hashes)
        self.bits = np.zeros(self.n_bits, dtype=np.uint8)
        self.n_added = 0

    def _indices(self, item):
        """TODO: hash the item twice with _splitmix64 (mix the
        first hash again with a different constant for the
        second), then return the n_hashes positions given by
        double hashing, base + i * step modulo n_bits, with
        step kept between 1 and n_bits - 1."""
        raise NotImplementedError("TODO: implement _indices")

    def add(self, item):
        """TODO: set the bit at every position _indices gives
        for this item, and count the item as added."""
        raise NotImplementedError("TODO: implement add")

    def might_contain(self, item):
        """TODO: return True only if the bit at every position
        _indices gives for this item is set."""
        raise NotImplementedError("TODO: implement might_contain")


def _check(name, fn):
    try:
        fn()
    except NotImplementedError:
        print(f"[TODO] {name} is not implemented yet")
        return False
    except Exception as exc:  # noqa: BLE001 - workbook feedback, not a test
        print(f"[ERROR] {name} raised {type(exc).__name__}: {exc}")
        return False
    print(f"[OK] {name} runs")
    return True


if __name__ == "__main__":
    holder = {}

    def _build():
        bloom = BloomFilter(n_bits=2048, n_hashes=7)
        for item in range(200):
            bloom.add(item)
        holder["bloom"] = bloom

    def _members():
        if "bloom" not in holder:
            raise NotImplementedError("TODO: implement add first")
        bloom = holder["bloom"]
        if not all(bloom.might_contain(item) for item in range(200)):
            raise AssertionError("every member should be found")

    def _false_positives():
        if "bloom" not in holder:
            raise NotImplementedError("TODO: implement add first")
        bloom = holder["bloom"]
        hits = sum(1 for item in range(200, 1200)
                   if bloom.might_contain(item))
        if not hits / 1000 < 0.02:
            raise AssertionError(
                "false positive rate should stay under 0.02")

    results = [
        _check("add", _build),
        _check("members all found", _members),
        _check("false positive rate", _false_positives),
    ]
    if all(results):
        print("All parts implemented. Now run: "
              "pytest test_bloom-filter.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
