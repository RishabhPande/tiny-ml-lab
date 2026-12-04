"""Gibbs sampling workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


class GibbsSampler:
    """TODO: Gibbs sampler for two correlated standard Gaussians."""

    def __init__(self, rho=0.5, seed=0):
        if not -1.0 < rho < 1.0:
            raise ValueError("rho must lie between -1 and 1")
        self.rho = float(rho)
        self.seed = int(seed)

    def sample(self, n_samples=20000, x0=0.0, y0=0.0, burn_in=2000):
        """TODO: start at x0 and y0 with a default_rng seeded
        by self.seed and conditional spread sqrt of 1 minus
        rho squared. Repeat burn_in plus n_samples times:
        draw x from a Gaussian with mean rho times y, then
        draw y from a Gaussian with mean rho times the new
        x. Throw away the first burn_in pairs, store the
        rest in self.samples_ as shape (n_samples, 2), store
        the lag-1 autocorrelation of the x draws in
        self.lag1_autocorr_, and return the samples."""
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
    gs = GibbsSampler(rho=0.5, seed=0)
    holder = {}

    def _sample():
        holder["draws"] = gs.sample(n_samples=20000, x0=0.0, y0=0.0, burn_in=2000)

    def _stats():
        draws = holder["draws"]
        if not np.all(np.abs(np.mean(draws, axis=0)) < 0.05):
            raise AssertionError("sample means are not within 0.05 of 0")
        if abs(np.corrcoef(draws.T)[0, 1] - 0.5) >= 0.05:
            raise AssertionError("sample correlation is not within 0.05 of 0.5")

    results = [
        _check("sample", _sample),
        _check("means near 0 and correlation near 0.5", _stats),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_gibbs_sampling.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
