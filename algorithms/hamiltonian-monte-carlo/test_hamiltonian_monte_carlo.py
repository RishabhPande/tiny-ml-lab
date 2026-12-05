"""Tests for Hamiltonian Monte Carlo: a step size of
0.25 with 10 leapfrog steps recovers the correlated
Gaussian means, variances and correlation at a high
acceptance rate, while a step size of 2.5 makes the
leapfrog simulation so inaccurate that nearly every
proposal is rejected and the chain never moves.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_hamiltonian_monte_carlo",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
HamiltonianMonteCarlo = _impl.HamiltonianMonteCarlo
target_grad_logpdf = _impl.target_grad_logpdf
target_logpdf = _impl.target_logpdf


def test_works():
    """With step size 0.25, 10 leapfrog steps and 4000
    kept draws, the chain recovers the target it reaches
    only through its score and gradient: both means
    within 0.1 of 0, both variances within 0.08 of 1,
    and the sample correlation within 0.05 of 0.8. The
    acceptance rate sits above 0.9, since the leapfrog
    trips nearly conserve energy. The gradient itself
    checks out against a finite difference of the log
    density at a fixed point.
    """
    point = np.array([0.7, -0.4])
    eps = 1e-6
    numeric = np.array([
        (target_logpdf(point + eps * np.eye(2)[i])
         - target_logpdf(point - eps * np.eye(2)[i])) / (2.0 * eps)
        for i in range(2)
    ])
    assert np.all(np.abs(target_grad_logpdf(point) - numeric) < 1e-4)

    hmc = HamiltonianMonteCarlo(step_size=0.25, n_leapfrog=10, seed=0)
    draws = hmc.sample(n_samples=4000, burn_in=1000)

    assert draws.shape == (4000, 2)
    assert np.all(np.abs(np.mean(draws, axis=0)) < 0.1)
    assert np.all(np.abs(np.var(draws, axis=0) - 1.0) < 0.08)
    assert abs(np.corrcoef(draws.T)[0, 1] - 0.8) < 0.05
    assert hmc.acceptance_rate_ > 0.9


def test_breaks():
    """With step size 2.5 the leapfrog steps overshoot
    so far that the simulated energy is wildly wrong
    and the energy check rejects nearly every proposal.
    The acceptance rate falls under 0.01 against the
    healthy run above 0.9, the chain repeats its
    starting point, and the sample variance is under
    0.01 against the target 1 in both coordinates.
    A bigger step is not a faster sampler here, it is
    no sampler at all: the draws describe one point,
    not the distribution.
    """
    wild = HamiltonianMonteCarlo(step_size=2.5, n_leapfrog=10, seed=0)
    draws = wild.sample(n_samples=4000, burn_in=1000)

    assert wild.acceptance_rate_ < 0.01
    assert np.all(np.var(draws, axis=0) < 0.01)
    assert np.all(np.abs(np.mean(draws, axis=0)) < 0.01)
