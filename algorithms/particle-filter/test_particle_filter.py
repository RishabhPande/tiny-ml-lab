"""Tests for the particle filter: on a straight track the
cloud's weighted mean beats the raw measurements by a wide
margin, while a cloud with no velocity jitter cannot follow
a sharp turn, because no particle can take up a new heading.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_particle_filter",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
ParticleFilter = _impl.ParticleFilter
make_straight_track = _impl.make_straight_track
make_turning_track = _impl.make_turning_track


def _rmse(estimates, truth):
    return float(np.sqrt(np.mean(np.sum((estimates - truth) ** 2, axis=1))))


def test_works():
    """On a straight track with measurement noise of standard
    deviation 1.0, the filtered RMSE is below 0.75 times the
    raw measurement RMSE, and the cloud's mean velocity at
    the end lands within 0.15 of the true velocity (0.5, 0.2)
    on both axes, so resampling has kept the headings the
    measurements reward and dropped the rest."""
    truth, measured = make_straight_track(seed=0)
    tracker = ParticleFilter(
        n_particles=500, process_noise=0.05, measurement_std=1.0, seed=0
    )
    estimates = tracker.track(measured)

    raw_rmse = _rmse(measured, truth)
    filtered_rmse = _rmse(estimates, truth)
    assert filtered_rmse < 0.75 * raw_rmse

    vx = float(tracker.particles_[:, 2].mean())
    vy = float(tracker.particles_[:, 3].mean())
    assert abs(vx - 0.5) < 0.15
    assert abs(vy - 0.2) < 0.15


def test_breaks():
    """The target runs east for 30 steps, then turns north.
    A filter with process noise 0.0 gives its particles no
    velocity jitter, and jitter is the only way a particle
    can change heading, so after resampling has settled the
    cloud on the eastward run its mean error over steps 32
    to 44 stays above 3.0. The same filter with process
    noise 0.3 lets particles take up the new heading and
    its mean error over the same window stays below 1.0.
    The failure is the locked cloud, not the measurements."""
    truth, measured = make_turning_track(seed=0)

    locked = ParticleFilter(
        n_particles=500, process_noise=0.0, measurement_std=0.5, seed=0
    )
    locked_est = locked.track(measured)
    locked_err = np.sqrt(np.sum((locked_est - truth) ** 2, axis=1))
    assert float(locked_err[32:45].mean()) > 3.0

    loose = ParticleFilter(
        n_particles=500, process_noise=0.3, measurement_std=0.5, seed=0
    )
    loose_est = loose.track(measured)
    loose_err = np.sqrt(np.sum((loose_est - truth) ** 2, axis=1))
    assert float(loose_err[32:45].mean()) < 1.0


def test_weights_keep_earlier_evidence_without_resampling():
    n, seed, measurement_std = 20, 7, 5.0
    measurements = np.array([[0.0, 0.0], [1.0, -1.0]])
    rng = np.random.default_rng(seed)
    initial = np.column_stack([rng.normal(scale=0.5, size=n) for _ in range(2)])
    velocities = np.column_stack([rng.normal(size=n) for _ in range(2)])
    weights = np.ones(n)
    expected = []
    for step, z in enumerate(measurements, start=1):
        positions = initial + step * velocities
        squared_distance = ((positions - z) ** 2).sum(axis=1)
        weights *= np.exp(-squared_distance / (2 * measurement_std ** 2))
        normalized = weights / weights.sum()
        assert 1.0 / np.sum(normalized ** 2) >= n / 2
        expected.append(normalized @ positions)

    tracker = ParticleFilter(n_particles=n, process_noise=0.0,
                             measurement_std=measurement_std, seed=seed)
    np.testing.assert_allclose(tracker.track(measurements), expected, atol=1e-14)
