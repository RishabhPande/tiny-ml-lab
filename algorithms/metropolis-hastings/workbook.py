"""Metropolis-Hastings workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import mixture_logpdf  # noqa: E402


class MetropolisHastings:
    """TODO: random-walk Metropolis-Hastings on the mixture target."""

    def __init__(self, proposal_scale=1.5, seed=0):
        if proposal_scale <= 0.0:
            raise ValueError("proposal_scale must be positive")
        self.proposal_scale = float(proposal_scale)
        self.seed = int(seed)

    def sample(self, n_samples=20000, x0=0.0, burn_in=2000):
        """TODO: start at x0 and score it with mixture_logpdf.
        Repeat burn_in plus n_samples times: propose a point
        a Gaussian step of width proposal_scale away, accept
        it when log of a uniform draw is below the new log
        density minus the old one, and count an acceptance
        either way. Throw away the first burn_in points,
        store the rest in self.samples_, the accepted share
        of all steps in self.acceptance_rate_, and the total
        step count in self.n_steps_, and return the samples."""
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
    mh = MetropolisHastings(proposal_scale=1.5, seed=0)
    holder = {}

    def _sample():
        holder["draws"] = mh.sample(n_samples=20000, x0=0.0, burn_in=2000)

    def _stats():
        draws = holder["draws"]
        if abs(np.mean(draws)) >= 0.3:
            raise AssertionError("sample mean is not within 0.3 of 0")
        if not 0.42 < np.mean(draws > 0) < 0.58:
            raise AssertionError("share of positive draws is not near 0.5")

    results = [
        _check("sample", _sample),
        _check("mean near 0 and both bumps visited", _stats),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_metropolis_hastings.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
