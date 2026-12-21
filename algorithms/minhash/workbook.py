"""MinHash workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


def _splitmix64(x):
    """A fixed 64-bit arithmetic mix, same on every run."""
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


class MinHash:
    """A MinHash signature over integer items, with TODO bodies."""

    def __init__(self, num_perm=256, seed=123):
        self.num_perm = int(num_perm)
        rng = np.random.default_rng(seed)
        self.offsets = rng.integers(
            0, 2 ** 63, size=self.num_perm, dtype=np.uint64)
        self.signature = np.full(
            self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        self.count = 0

    def add_all(self, items):
        """TODO: hash every item under every offset with
        _splitmix64, take the smallest hash per offset over
        the whole set, and keep the smaller of that and the
        current signature entry, entry by entry."""
        raise NotImplementedError("TODO: implement add_all")

    def jaccard(self, other):
        """TODO: return the fraction of signature entries
        that equal the other sketch's entries, after
        checking both sketches use the same number of
        hashes and neither set is empty."""
        raise NotImplementedError("TODO: implement jaccard")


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
        sketch_a = MinHash(num_perm=256)
        sketch_a.add_all(range(1000))
        sketch_b = MinHash(num_perm=256)
        sketch_b.add_all(range(500, 1500))
        holder["a"] = sketch_a
        holder["b"] = sketch_b

    def _close():
        if "a" not in holder:
            raise NotImplementedError("TODO: implement add_all first")
        est = holder["a"].jaccard(holder["b"])
        if not abs(est - 1.0 / 3.0) < 0.02:
            raise AssertionError(
                "a similarity of one third should read back "
                "within two points")

    def _identical():
        if "a" not in holder:
            raise NotImplementedError("TODO: implement add_all first")
        same = MinHash(num_perm=256)
        same.add_all(range(1000))
        if holder["a"].jaccard(same) != 1.0:
            raise AssertionError(
                "identical sets should read back as exactly one")

    results = [
        _check("add_all", _build),
        _check("similarity estimate", _close),
        _check("identical sets", _identical),
    ]
    if all(results):
        print("All parts implemented. Now run: "
              "pytest test_minhash.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
