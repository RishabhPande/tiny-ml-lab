"""Rejection Sampling workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import TRUE_MAX, TRUE_MEAN, unnorm_density  # noqa: E402


class RejectionSampler:
    """TODO: rejection sampling with a uniform proposal on [0, 1]."""

    def __init__(self, envelope=TRUE_MAX, seed=0):
        if envelope <= 0.0:
            raise ValueError("envelope must be positive")
        self.envelope = float(envelope)
        self.seed = int(seed)

    def sample(self, n_samples=4000):
        """TODO: with a default_rng seeded by self.seed, repeat
        until n_samples points are kept: draw x uniform on
        [0, 1] and u uniform on [0, 1], count the try, and keep
        x when u <= unnorm_density(x) / self.envelope. Store
        the total tries in self.n_tries_, the kept share in
        self.acceptance_rate_, and return the kept points as
        an array."""
        raise NotImplementedError("TODO: implement sample")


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
    sampler = RejectionSampler(envelope=TRUE_MAX, seed=0)
    holder = {}

    def _sample():
        holder["draws"] = sampler.sample(n_samples=4000)

    def _stats():
        draws = holder["draws"]
        if abs(draws.mean() - TRUE_MEAN) >= 0.02:
            raise AssertionError("sample mean is not within 0.02 of the true mean")
        if abs(sampler.acceptance_rate_ - 0.05 / TRUE_MAX) >= 0.04:
            raise AssertionError("acceptance rate is not near the area ratio")

    results = [
        _check("sample", _sample),
        _check("mean near 2/3 and acceptance rate near 0.474", _stats),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_rejection_sampling.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
