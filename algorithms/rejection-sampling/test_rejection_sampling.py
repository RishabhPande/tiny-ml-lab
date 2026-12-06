"""Tests for rejection sampling: with a valid envelope the samples
match the Beta(4, 2) target, but an envelope set below the true
peak flattens that peak and quietly biases the samples while the
acceptance rate goes up.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_rejection_sampling",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
TRUE_MAX = _impl.TRUE_MAX
TRUE_MEAN = _impl.TRUE_MEAN
TRUE_VAR = _impl.TRUE_VAR
RejectionSampler = _impl.RejectionSampler


def test_works():
    """With a valid envelope, samples match the Beta(4, 2) target."""
    sampler = RejectionSampler(envelope=TRUE_MAX, seed=0)
    draws = sampler.sample(4000)
    assert draws.shape == (4000,)
    assert np.all((draws >= 0.0) & (draws <= 1.0))
    # True mean is 2/3 and true variance is about 0.0317.
    assert abs(draws.mean() - TRUE_MEAN) < 0.02
    assert abs(draws.var() - TRUE_VAR) < 0.006
    # True share above 0.6 is 0.663.
    assert abs(float(np.mean(draws > 0.6)) - 0.663) < 0.04
    # Acceptance rate should sit near the area ratio 0.05 / TRUE_MAX.
    assert abs(sampler.acceptance_rate_ - 0.05 / TRUE_MAX) < 0.04


def test_breaks():
    """An envelope below the true peak silently flattens the peak.

    With M set to half the true maximum, every point near the peak
    is accepted, so the accepted density is capped flat there. The
    run looks healthier (a higher acceptance rate) while the
    samples drift away from the target: the share above 0.6 falls
    well short of the true 0.663 and the mean drops.
    """
    good = RejectionSampler(envelope=TRUE_MAX, seed=0)
    good_draws = good.sample(4000)
    bad = RejectionSampler(envelope=0.5 * TRUE_MAX, seed=0)
    bad_draws = bad.sample(4000)
    # The invalid envelope accepts more, not less.
    assert bad.acceptance_rate_ > good.acceptance_rate_
    # But its samples near the peak are thinned out by the flat cap.
    assert float(np.mean(bad_draws > 0.6)) < float(np.mean(good_draws > 0.6)) - 0.05
    assert float(np.mean(bad_draws > 0.6)) < 0.663 - 0.05
    assert bad_draws.mean() < good_draws.mean() - 0.015
