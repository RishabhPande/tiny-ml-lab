"""Count-min sketch workbook: fill in the TODOs, then run this file.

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


class CountMinSketch:
    """A count-min sketch over integer items, with TODO bodies."""

    def __init__(self, width=2000, depth=5):
        self.width = int(width)
        self.depth = int(depth)
        self.table = np.zeros((self.depth, self.width),
                              dtype=np.int64)
        self.total = 0

    def _column(self, row, item):
        """TODO: mix the item with a different constant for
        each row, hash the result with _splitmix64, and
        return the hash modulo the width, so each row sends
        the item to its own column."""
        raise NotImplementedError("TODO: implement _column")

    def update(self, item, count=1):
        """TODO: add count to the counter _column picks in
        every row, and add count to the running total."""
        raise NotImplementedError("TODO: implement update")

    def estimate(self, item):
        """TODO: return the smallest of the counters _column
        picks for this item, one per row. The minimum is the
        point: it is the counter the fewest other items
        managed to inflate."""
        raise NotImplementedError("TODO: implement estimate")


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
        sketch = CountMinSketch(width=2000, depth=5)
        for _ in range(500):
            sketch.update(0)
        for item in range(10, 1010):
            sketch.update(item)
        holder["sketch"] = sketch

    def _heavy():
        if "sketch" not in holder:
            raise NotImplementedError("TODO: implement update first")
        est = holder["sketch"].estimate(0)
        if not abs(est - 500) <= 5:
            raise AssertionError(
                "the heavy item should read back close to 500")

    def _light():
        if "sketch" not in holder:
            raise NotImplementedError("TODO: implement update first")
        sketch = holder["sketch"]
        if not max(sketch.estimate(item)
                   for item in range(10, 1010)) <= 5:
            raise AssertionError(
                "items seen once should read back as a few at most")

    results = [
        _check("update", _build),
        _check("heavy item count", _heavy),
        _check("light item counts", _light),
    ]
    if all(results):
        print("All parts implemented. Now run: "
              "pytest test_count-min-sketch.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
