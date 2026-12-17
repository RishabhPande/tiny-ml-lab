"""Tests for the Kalman filter: on a straight track the
filtered positions beat the raw measurements by a wide
margin, while a filter with near-zero process noise cannot
follow a sharp turn and lags far behind the target.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_kalman_filter",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
KalmanFilter = _impl.KalmanFilter
make_straight_track = _impl.make_straight_track
make_turning_track = _impl.make_turning_track


def _rmse(estimates, truth):
    return float(np.sqrt(np.mean(np.sum((estimates - truth) ** 2, axis=1))))


def test_works():
    """On a straight track with measurement noise of standard
    deviation 1.0, the filtered RMSE is below 0.75 times the
    raw measurement RMSE, and the velocity estimate averaged
    over the last 10 steps lands within 0.15 of the true
    velocity (0.5, 0.2) on both axes, so the filter has
    recovered the motion, not just smoothed the points."""
    truth, measured = make_straight_track(seed=0)
    tracker = KalmanFilter(process_noise=0.01, measurement_noise=1.0)
    filtered = tracker.track(measured)

    raw_rmse = _rmse(measured, truth)
    filtered_rmse = _rmse(filtered, truth)
    assert filtered_rmse < 0.75 * raw_rmse

    vx = float(tracker.states_[-10:, 2].mean())
    vy = float(tracker.states_[-10:, 3].mean())
    assert abs(vx - 0.5) < 0.15
    assert abs(vy - 0.2) < 0.15


def test_breaks():
    """The target runs east for 30 steps, then turns north.
    A filter with process noise 1e-6 has all but ruled out a
    velocity change, so after the turn its estimate keeps
    sailing east and the mean error over steps 32 to 44 stays
    above 3.0. The same filter with process noise 0.1 believes
    a turn is possible and its mean error over the same window
    stays below 1.0. The failure is the frozen motion model,
    not the measurements."""
    truth, measured = make_turning_track(seed=0)

    frozen = KalmanFilter(process_noise=1e-6, measurement_noise=0.25)
    frozen_est = frozen.track(measured)
    frozen_err = np.sqrt(np.sum((frozen_est - truth) ** 2, axis=1))
    assert float(frozen_err[32:45].mean()) > 3.0

    tuned = KalmanFilter(process_noise=0.1, measurement_noise=0.25)
    tuned_est = tuned.track(measured)
    tuned_err = np.sqrt(np.sum((tuned_est - truth) ** 2, axis=1))
    assert float(tuned_err[32:45].mean()) < 1.0


def test_empty_track_after_nonempty_track_clears_previous_states():
    tracker = KalmanFilter()
    tracker.track([[1.0, 2.0]])
    positions = tracker.track(np.empty((0, 2)))
    assert positions.shape == (0, 2)
    assert tracker.states_.shape == (0, 4)
    np.testing.assert_array_equal(tracker.track([[3.0, 4.0]]), [[3.0, 4.0]])
