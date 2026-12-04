"""Tests for Gibbs sampling: at rho 0.5 the sampler
recovers the joint means, variances and correlation,
while at rho 0.999 the conditional steps shrink so
far that successive draws are near copies and a 2000
draw run reports under half the target variance.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_gibbs_sampling",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
GibbsSampler = _impl.GibbsSampler


def test_works():
    """With rho 0.5 and 20000 kept draws, the chain
    recovers the target it only reaches one conditional
    at a time: both means within 0.05 of 0, both
    variances within 0.08 of 1, the sample correlation
    within 0.05 of 0.5, and lag-1 autocorrelation of x
    under 0.4, so the draws carry real information.
    """
    gs = GibbsSampler(rho=0.5, seed=0)
    draws = gs.sample(n_samples=20000, x0=0.0, y0=0.0, burn_in=2000)

    assert draws.shape == (20000, 2)
    assert np.all(np.abs(np.mean(draws, axis=0)) < 0.05)
    assert np.all(np.abs(np.var(draws, axis=0) - 1.0) < 0.08)
    assert abs(np.corrcoef(draws.T)[0, 1] - 0.5) < 0.05
    assert gs.lag1_autocorr_ < 0.4


def test_breaks():
    """With rho 0.999 the conditional standard
    deviation is about 0.045, so each sweep barely
    moves the chain. In 2000 draws from the origin the
    lag-1 autocorrelation of x sits above 0.99, the
    sample variance is under 0.6 against the target 1,
    and the sample mean is off by more than 0.5 against
    the target 0. The chain has not mixed: 2000 draws
    carry the information of a handful of independent
    points, and the summary statistics show it.
    """
    stuck = GibbsSampler(rho=0.999, seed=0)
    draws = stuck.sample(n_samples=2000, x0=0.0, y0=0.0, burn_in=0)

    assert stuck.lag1_autocorr_ > 0.99
    assert np.all(np.var(draws, axis=0) < 0.6)
    assert np.all(np.abs(np.mean(draws, axis=0)) > 0.5)
