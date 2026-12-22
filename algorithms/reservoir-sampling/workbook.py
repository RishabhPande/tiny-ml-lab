"""Reservoir Sampling workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


class ReservoirSampler:
    """A fixed size uniform sample of a stream, with TODO bodies."""

    def __init__(self, k=100, seed=42):
        if int(k) < 1:
            raise ValueError("k must be at least 1")
        self.k = int(k)
        self.rng = np.random.default_rng(seed)
        self.reservoir = []
        self.seen = 0

    def add(self, item):
        """TODO: count the item. While the reservoir is not
        full, append it. After that, with index set to the
        count before this item, draw a whole number from 0
        to index and replace the reservoir entry with that
        index when the draw lands under k."""
        raise NotImplementedError("TODO: implement add")

    def add_all(self, items):
        """TODO: offer every item, in order, through add."""
        raise NotImplementedError("TODO: implement add_all")

    def sample(self):
        """Return the current reservoir as a list."""
        return list(self.reservoir)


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
        sampler = ReservoirSampler(k=1000)
        sampler.add_all(range(10000))
        holder["sampler"] = sampler

    def _size():
        if "sampler" not in holder:
            raise NotImplementedError("TODO: implement add_all first")
        sampler = holder["sampler"]
        if sampler.seen != 10000 or len(sampler.sample()) != 1000:
            raise AssertionError(
                "a 1000 slot reservoir over 10000 items should "
                "count 10000 and keep 1000")

    def _mix():
        if "sampler" not in holder:
            raise NotImplementedError("TODO: implement add_all first")
        sample = holder["sampler"].sample()
        if not abs(float(np.mean(sample)) - 4999.5) < 300.0:
            raise AssertionError(
                "the sample mean should land near the true 4999.5")

    results = [
        _check("add_all fills the reservoir", _build),
        _check("every item counted, exactly k kept", _size),
        _check("sample mean near the stream mean", _mix),
    ]
    if all(results):
        print("Self-check OK. Now peek at impl.py and compare.")
    else:
        print("Keep going: fill the TODOs above and run again.")
