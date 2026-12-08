"""Bootstrap workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import bootstrap_replicates  # noqa: E402


class Bootstrap:
    """TODO: bootstrap standard errors and percentile intervals."""

    def __init__(self, data, seed=0):
        data = np.asarray(data, dtype=float)
        if data.ndim != 1 or data.size == 0:
            raise ValueError("data must be a non-empty 1D array")
        self.data = data
        self.seed = int(seed)

    def replicates(self, statistic, n_resamples=2000):
        """TODO: return bootstrap_replicates on self.data with
        the given statistic, n_resamples, and self.seed."""
        raise NotImplementedError("TODO: implement replicates")

    def standard_error(self, statistic, n_resamples=2000):
        """TODO: return the standard deviation (ddof 1) of the
        replicates of statistic, as a float."""
        raise NotImplementedError("TODO: implement standard_error")

    def percentile_ci(self, statistic, n_resamples=2000, level=0.95):
        """TODO: check level is between 0 and 1, take the
        replicates of statistic, and return the pair of
        percentiles at the two tails of the given level, as
        floats: the low percentile is 100 times (1 - level) / 2
        and the high one is 100 times (1 - (1 - level) / 2)."""
        raise NotImplementedError("TODO: implement percentile_ci")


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
    rng = np.random.default_rng(1)
    sample = rng.normal(5.0, 2.0, 200)
    boot = Bootstrap(sample, seed=0)
    holder = {}

    def _se():
        holder["se"] = boot.standard_error(np.mean, n_resamples=2000)

    def _se_value():
        formula = float(np.std(sample, ddof=1) / np.sqrt(sample.size))
        if abs(holder["se"] - formula) / formula >= 0.15:
            raise AssertionError("standard error is not within 15 percent of the formula value")

    def _ci():
        low, high = boot.percentile_ci(np.mean, n_resamples=2000)
        if not (low < 5.0 < high):
            raise AssertionError("interval does not cover the true mean 5.0")

    results = [
        _check("standard_error", _se),
        _check("standard error near the formula value", _se_value),
        _check("percentile_ci covers 5.0", _ci),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_bootstrap.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
