"""Tests for Metropolis-Hastings: a proposal width of 1.5
samples both bumps of the mixture in the right
proportions, while a width of 0.05 is accepted almost
every step yet never crosses the valley between the
bumps, so the chain reports one bump as the whole
distribution.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_metropolis_hastings",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
MetropolisHastings = _impl.MetropolisHastings
mixture_logpdf = _impl.mixture_logpdf


def test_works():
    """With proposal width 1.5 and 20000 kept draws, the
    chain recovers the target it can only score: mean
    within 0.3 of 0, std within 0.35 of sqrt(10), and a
    share of positive draws between 0.42 and 0.58, since
    half the mass sits on each side. The acceptance rate
    sits in a healthy middle band, and the scorer itself
    checks out: the two bump centers score equal, and
    both score far above the valley at 0.
    """
    assert abs(float(mixture_logpdf(-3.0))
               - float(mixture_logpdf(3.0))) < 1e-9
    assert float(mixture_logpdf(3.0)) > float(mixture_logpdf(0.0)) + 1.0

    mh = MetropolisHastings(proposal_scale=1.5, seed=0)
    draws = mh.sample(n_samples=20000, x0=0.0, burn_in=2000)

    assert draws.shape == (20000,)
    assert abs(np.mean(draws)) < 0.3
    assert abs(np.std(draws) - np.sqrt(10.0)) < 0.35
    assert 0.42 < np.mean(draws > 0) < 0.58
    assert 0.2 < mh.acceptance_rate_ < 0.9


def test_breaks():
    """With proposal width 0.05, started at -3, the chain
    accepts over 95 percent of its steps and still fails:
    each step is so small that crossing the 6-wide valley
    to the other bump would take a long, unlikely run in
    one direction, and in 20000 steps it never happens.
    Under 1 percent of the draws are positive against the
    target half, the mean sits below -2 against the
    target 0, and the std is under 1.2 against the target
    3.162. A near-perfect acceptance rate is not a health
    check here; it is the symptom, because steps that
    small are almost never worth rejecting.
    """
    tiny = MetropolisHastings(proposal_scale=0.05, seed=0)
    draws = tiny.sample(n_samples=20000, x0=-3.0, burn_in=2000)

    assert tiny.acceptance_rate_ > 0.95
    assert np.mean(draws > 0) < 0.01
    assert np.mean(draws) < -2.0
    assert np.std(draws) < 1.2
