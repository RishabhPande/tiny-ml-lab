"""Tests for conformal-prediction: split conformal
intervals cover 92.7 percent of fresh points at a 90
percent target, but only 20.9 percent once the process
shifts and the truth bends away from the fitted line.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_conformal_prediction",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
SplitConformalRegressor = _impl.SplitConformalRegressor
make_data = _impl.make_data


def test_works():
    """Calibrated intervals keep the 90 percent promise."""
    train, calibration, test, _ = make_data()
    x_train, y_train = train
    x_cal, y_cal = calibration
    x_test, y_test = test

    # The splits really are the splits described: the
    # stated sizes, x inside 0 to 5, and a sample slope
    # of y on x near the true 2.
    assert len(x_train) == 400 and len(x_cal) == 400
    assert len(x_test) == 2000
    assert float(np.max(x_test)) <= 5.0
    rough_slope = float(np.cov(x_test, y_test)[0, 1]
                        / np.var(x_test))
    assert abs(rough_slope - 2.0) < 0.1

    model = SplitConformalRegressor(alpha=0.10)
    model.fit(x_train, y_train)
    slope, intercept = model.coef_

    # The fitted line lands near the true line.
    assert abs(float(slope) - 2.0) < 0.15
    assert abs(float(intercept)) < 0.3

    model.calibrate(x_cal, y_cal)

    # The half width is a plausible 90 percent residual
    # quantile for noise with spread 0.5: near 0.9, well
    # above the median residual and well below the worst.
    assert 0.7 < model.half_width_ < 1.1

    # Every interval has exactly that width, twice the
    # half width, and is centered on the point prediction.
    lower, upper = model.predict_interval(x_test)
    widths = upper - lower
    assert np.allclose(widths, 2.0 * model.half_width_)
    centers = 0.5 * (lower + upper)
    assert np.allclose(centers, model.predict(x_test))

    # Coverage on 2000 fresh points from the same process
    # keeps the promise: at least the 0.90 target, and not
    # so far above it that the intervals are useless. This
    # fixed seed lands at 0.9265.
    cov = model.coverage(x_test, y_test)
    assert 0.90 <= cov <= 0.96
    assert abs(cov - 0.9265) < 0.005


def test_breaks():
    """Coverage collapses when the process shifts.

    The shifted split draws x from 5 to 10, a range the
    fit and the calibration never saw, and past 5 the
    truth bends upward by 0.8 times (x - 5) squared. The
    line keeps extrapolating straight, so by x equal to
    10 the truth sits about 20 units above the line while
    the interval is still only about 0.9 wide. Nothing in
    the calibration data warns about this: the residuals
    there were honest. The conformal promise needs the
    future to be exchangeable with the calibration past,
    and a shifted process breaks exactly that, so
    coverage falls from 0.9265 to 0.209, less than a
    quarter of the promised 0.90.
    """
    train, calibration, test, shifted = make_data()
    x_test, y_test = test
    x_shift, y_shift = shifted

    model = SplitConformalRegressor(alpha=0.10)
    model.fit(*train)
    model.calibrate(*calibration)

    same = model.coverage(x_test, y_test)
    moved = model.coverage(x_shift, y_shift)

    # Same process: the promise holds.
    assert same >= 0.90

    # Shifted process: coverage lands at 0.209 on this
    # fixed seed, under a quarter of the target, and the
    # typical miss is many times the interval half width.
    assert abs(moved - 0.209) < 0.02
    assert moved < 0.30
    assert same - moved > 0.6
    mean_miss = float(np.mean(np.abs(
        y_shift - model.predict(x_shift))))
    assert mean_miss > 5.0 * model.half_width_


def test_too_few_calibration_points_widen_to_infinity():
    """Five points cannot back a 90 percent promise: the
    rank ceil(6 * 0.9) is 6, past the 5 residuals, so the
    interval must be unbounded rather than quietly
    narrower. Nine points are the fewest that can.
    """
    model = SplitConformalRegressor(alpha=0.10)
    model.fit([0.0, 1.0, 2.0], [0.0, 2.0, 4.0])
    x = np.arange(9.0)
    y = 2.0 * x + x / 10.0

    model.calibrate(x[:5], y[:5])
    assert model.half_width_ == np.inf
    assert model.coverage([100.0], [-50.0]) == 1.0

    model.calibrate(x, y)
    assert np.isclose(model.half_width_, 0.8)
