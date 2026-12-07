"""Importance Sampling workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import CUTOFF, TRUE_TAIL, normal_pdf  # noqa: E402


class ImportanceSampler:
    """TODO: estimate P(Z > CUTOFF) from a shifted normal proposal."""

    def __init__(self, proposal_mean=4.0, proposal_sd=1.0, seed=0):
        if proposal_sd <= 0.0:
            raise ValueError("proposal_sd must be positive")
        self.proposal_mean = float(proposal_mean)
        self.proposal_sd = float(proposal_sd)
        self.seed = int(seed)

    def estimate(self, n_samples=20000):
        """TODO: with a default_rng seeded by self.seed, draw
        n_samples points from the normal with mean
        self.proposal_mean and sd self.proposal_sd. Give each draw
        x the weight normal_pdf(x) divided by the proposal density
        at x, and return the mean of (x > CUTOFF) times the
        weights, as a float. Also store, over the draws that land
        in the event region only, the effective sample size (the
        sum of those weights squared, divided by the sum of their
        squares) in self.ess_ and the largest of those weights
        divided by their total in self.max_weight_share_. Store
        0.0 for both when no draw lands in the region."""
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
    sampler = ImportanceSampler(proposal_mean=4.0, proposal_sd=1.0, seed=0)
    holder = {}

    def _estimate():
        holder["est"] = sampler.estimate(n_samples=20000)

    def _stats():
        est = holder["est"]
        if abs(est - TRUE_TAIL) / TRUE_TAIL >= 0.25:
            raise AssertionError("estimate is not within 25 percent of the true value")
        if sampler.ess_ <= 500.0:
            raise AssertionError("effective sample size is too low")

    results = [
        _check("estimate", _estimate),
        _check("estimate near 3.167e-05 with ESS above 500", _stats),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_importance_sampling.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
