"""Tests for importance sampling: a proposal centered on the rare
event recovers P(Z > 4) from 20,000 draws, but a proposal shifted
the wrong way never visits the event region and reports exactly
zero, with no warning in the output.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_importance_sampling",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
TRUE_TAIL = _impl.TRUE_TAIL
ImportanceSampler = _impl.ImportanceSampler


def test_works():
    """A proposal centered at 4 recovers the true tail probability."""
    sampler = ImportanceSampler(proposal_mean=4.0, proposal_sd=1.0, seed=0)
    est = sampler.estimate(20000)
    # True P(Z > 4) is about 3.167e-05.
    assert abs(est - TRUE_TAIL) / TRUE_TAIL < 0.25
    # The weights are spread over many draws, not carried by one.
    assert sampler.ess_ > 500.0
    assert sampler.max_weight_share_ < 0.05


def test_breaks():
    """A proposal shifted the wrong way reports exactly zero.

    Sampling from N(-4, 1) essentially never produces a draw above
    4, so every event indicator is zero and the weighted estimate
    is 0.0, not a small number with a wide error bar. More samples
    do not help: the missing region is never visited, so the bias
    never shrinks. Plain Monte Carlo has the same blind spot at
    this sample size, which is the whole reason the proposal has
    to be aimed at the event.
    """
    bad = ImportanceSampler(proposal_mean=-4.0, proposal_sd=1.0, seed=0)
    bad_est = bad.estimate(20000)
    assert bad_est == 0.0
    assert bad_est < 0.01 * TRUE_TAIL

    rng = np.random.default_rng(0)
    naive = float(np.mean(rng.standard_normal(20000) > 4.0))
    assert naive < 0.2 * TRUE_TAIL or naive == 0.0

    good = ImportanceSampler(proposal_mean=4.0, proposal_sd=1.0, seed=0)
    good_est = good.estimate(20000)
    assert abs(good_est - TRUE_TAIL) / TRUE_TAIL < 0.25
