"""Tests for the bootstrap: resampling recovers the standard error
of a mean with no formula, but a bootstrap maximum can never beat
the sample maximum, so its interval for an upper limit tops out
below the true value every time.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_bootstrap",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
Bootstrap = _impl.Bootstrap
bootstrap_replicates = _impl.bootstrap_replicates


def test_works():
    """The bootstrap standard error of a mean matches the formula."""
    rng = np.random.default_rng(1)
    sample = rng.normal(5.0, 2.0, 200)

    boot = Bootstrap(sample, seed=0)
    se = boot.standard_error(np.mean, n_resamples=2000)
    formula_se = float(np.std(sample, ddof=1) / np.sqrt(sample.size))
    # Two routes to the same quantity agree to within 15 percent.
    assert abs(se - formula_se) / formula_se < 0.15

    low, high = boot.percentile_ci(np.mean, n_resamples=2000)
    # The 95 percent interval covers the true mean and has a sane width.
    assert low < 5.0 < high
    assert 0.3 < (high - low) < 0.9

    reps = bootstrap_replicates(sample, np.median, n_resamples=2000, seed=0)
    assert reps.shape == (2000,)
    assert abs(float(np.mean(reps)) - float(np.median(sample))) < 0.15


def test_breaks():
    """A bootstrap maximum never beats the sample maximum.

    The data are 100 draws from Uniform(0, 1), so the true upper
    limit is 1.0 and the sample maximum sits just below it. Every
    resample is built only from observed values, so its maximum
    is at most the sample maximum, and it equals the sample
    maximum whenever that one point is drawn at least once, which
    happens in about 63 percent of resamples. The bootstrap
    distribution is a spike at the sample max, its percentile
    interval tops out at the sample max, and the true limit 1.0
    sits above that top, outside the interval, every time. More
    resamples do not help: the missing values above the sample
    maximum are never in the data to be drawn.
    """
    rng = np.random.default_rng(0)
    uniform = rng.uniform(0.0, 1.0, 100)
    sample_max = float(np.max(uniform))
    assert sample_max < 1.0

    boot = Bootstrap(uniform, seed=0)
    reps = boot.replicates(np.max, n_resamples=2000)
    # Nothing unobserved can appear: no replicate beats the sample max.
    assert float(np.max(reps)) == sample_max
    # And the distribution is a spike, not a smooth spread.
    assert float(np.mean(reps == sample_max)) > 0.5

    low, high = boot.percentile_ci(np.max, n_resamples=2000)
    assert high == sample_max
    # The true upper limit sits above the whole interval.
    assert high < 1.0

    # The same machinery is fine on a smooth statistic of this data.
    mean_low, mean_high = boot.percentile_ci(np.mean, n_resamples=2000)
    assert mean_low < 0.5 < mean_high
