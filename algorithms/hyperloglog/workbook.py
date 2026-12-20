"""HyperLogLog workbook: fill in the TODOs, then run this file.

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


def _alpha(m):
    """The HyperLogLog bias constant for m registers."""
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


class HyperLogLog:
    """A HyperLogLog sketch over integer items, with TODO bodies."""

    def __init__(self, b=10):
        self.b = int(b)
        self.m = 1 << self.b
        self.registers = np.zeros(self.m, dtype=np.int64)

    def add(self, item):
        """TODO: hash the item with _splitmix64, use the top
        b bits as the register index, count the position of
        the first 1 bit in the remaining bits (from one) as
        rho, and keep rho in the register if it is the
        largest seen there so far."""
        raise NotImplementedError("TODO: implement add")

    def estimate(self):
        """TODO: return alpha times m squared over the sum
        of 2 ** -register over all registers. If that raw
        value is at most 2.5 times m and some registers are
        still zero, return m times log(m over the number of
        zero registers) instead."""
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
        sketch = HyperLogLog(b=10)
        for item in range(10000):
            sketch.add(item)
        holder["sketch"] = sketch

    def _close():
        if "sketch" not in holder:
            raise NotImplementedError("TODO: implement add first")
        est = holder["sketch"].estimate()
        if not abs(est - 10000) / 10000 < 0.05:
            raise AssertionError(
                "10000 distinct items should read back within 5 percent")

    def _repeats():
        if "sketch" not in holder:
            raise NotImplementedError("TODO: implement add first")
        sketch = holder["sketch"]
        before = sketch.estimate()
        for item in range(10000):
            sketch.add(item)
        if sketch.estimate() != before:
            raise AssertionError(
                "adding the same items again should change nothing")

    results = [
        _check("add", _build),
        _check("distinct estimate", _close),
        _check("repeats change nothing", _repeats),
    ]
    if all(results):
        print("All parts implemented. Now run: "
              "pytest test_hyperloglog.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
