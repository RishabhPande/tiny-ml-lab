"""Hamiltonian Monte Carlo workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import target_grad_logpdf, target_logpdf  # noqa: E402


class HamiltonianMonteCarlo:
    """TODO: Hamiltonian Monte Carlo on the correlated Gaussian."""

    def __init__(self, step_size=0.25, n_leapfrog=10, seed=0):
        if step_size <= 0.0:
            raise ValueError("step_size must be positive")
        if n_leapfrog < 1:
            raise ValueError("n_leapfrog must be at least 1")
        self.step_size = float(step_size)
        self.n_leapfrog = int(n_leapfrog)
        self.seed = int(seed)

    def _leapfrog(self, x, p):
        """TODO: take a half momentum step along the gradient
        at x, then alternate full position steps with full
        momentum steps for n_leapfrog steps, closing with a
        half momentum step, and return the final position
        and momentum."""
        raise NotImplementedError("TODO: implement _leapfrog")

    def sample(self, n_samples=4000, x0=None, burn_in=1000):
        """TODO: start at x0, or at the origin when x0 is
        None, with a default_rng seeded by self.seed.
        Repeat burn_in plus n_samples times: draw a fresh
        standard Gaussian momentum, run _leapfrog, and
        accept the end point when the log of a uniform
        draw is below the old total energy minus the new
        one, where total energy is minus the log density
        plus half the squared momentum. Throw away the
        first burn_in points, store the rest in
        self.samples_, the accepted share of all proposals
        in self.acceptance_rate_, and the total proposal
        count in self.n_steps_, and return the samples."""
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
    hmc = HamiltonianMonteCarlo(step_size=0.25, n_leapfrog=10, seed=0)
    holder = {}

    def _sample():
        holder["draws"] = hmc.sample(n_samples=4000, burn_in=1000)

    def _stats():
        draws = holder["draws"]
        if not np.all(np.abs(np.var(draws, axis=0) - 1.0) < 0.08):
            raise AssertionError("sample variances are not within 0.08 of 1")
        if abs(np.corrcoef(draws.T)[0, 1] - 0.8) >= 0.05:
            raise AssertionError("sample correlation is not within 0.05 of 0.8")

    results = [
        _check("sample", _sample),
        _check("variances near 1 and correlation near 0.8", _stats),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_hamiltonian_monte_carlo.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
