"""Tests for Gaussian process regression: with a length scale
matched to the data it tracks a sine wave closely and its
error bars grow away from the data, and with a length scale far
wider than the data range the kernel goes nearly constant and
the prediction flattens toward the training mean.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_gaussian_process", os.path.join(os.path.dirname(__file__), "impl.py")
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
GaussianProcessRegressor = _impl.GaussianProcessRegressor
make_wave = _impl.make_wave
r2_score = _impl.r2_score


def test_works():
    """On a sine wave sampled at 24 points with noise 0.1, a
    length scale of 1.0 scores an R2 above 0.95 on a clean test
    grid. The predictive standard deviation at x = 12, far
    outside the training range [0, 6], is larger than the one
    in the middle of the data, which is the uncertainty doing
    its job."""
    X_train, y_train, X_test, y_test = make_wave(seed=0)
    model = GaussianProcessRegressor(length_scale=1.0, noise_std=0.1)
    model.fit(X_train, y_train)
    mean, std = model.predict(X_test)

    assert r2_score(y_test, mean) > 0.95
    _, far_std = model.predict(np.array([[12.0]]))
    assert far_std[0] > std[30]


def test_breaks():
    """With length scale 10.0 on data spanning only [0, 6], the
    method scores an R2 below 0.3 on the same wave where length
    scale 1.0 scores above 0.95. Every distance is tiny next to
    the length scale, so the kernel matrix is nearly constant,
    the weights stop depending on position, and the prediction
    flattens toward the training mean. No extra data fixes a
    kernel that cannot tell near from far."""
    X_train, y_train, X_test, y_test = make_wave(seed=0)

    wide = GaussianProcessRegressor(length_scale=10.0, noise_std=0.1)
    wide.fit(X_train, y_train)
    wide_mean, _ = wide.predict(X_test)
    assert r2_score(y_test, wide_mean) < 0.3

    matched = GaussianProcessRegressor(length_scale=1.0, noise_std=0.1)
    matched.fit(X_train, y_train)
    matched_mean, _ = matched.predict(X_test)
    assert r2_score(y_test, matched_mean) > 0.95

def test_rbf_kernel_keeps_small_separations_at_large_offsets():
    left = np.array([[0.0, 0.0], [1.0, 1.0]])
    right = np.array([[0.0, 1.0], [2.0, 3.0], [1.0, 1.0]])
    offset = np.array([1e9, -2e9])
    expected = 4.0 * np.exp(-np.array([[1.0, 13.0, 2.0], [1.0, 5.0, 0.0]]) / 8)
    result = _impl.rbf_kernel(left + offset, right + offset,
                              length_scale=2.0, signal_std=2.0)
    np.testing.assert_allclose(result, expected)


def test_gaussian_process_prediction_is_translation_invariant():
    train = np.array([[0.0], [1.0], [3.0]])
    query = np.array([[0.5], [2.0], [6.0]])
    y = np.array([0.0, 1.0, -1.0])
    expected = GaussianProcessRegressor().fit(train, y).predict(query)
    shifted = GaussianProcessRegressor().fit(train + 1e9, y).predict(query + 1e9)
    np.testing.assert_allclose(shifted, expected, atol=1e-12)


def test_centered_targets_follow_a_shift_in_the_target():
    X_train, y_train, X_test, y_test = make_wave(seed=0)
    query = np.vstack([X_test, [[100.0]]])
    base = GaussianProcessRegressor(center_y=True).fit(X_train, y_train)
    shifted = GaussianProcessRegressor(center_y=True).fit(X_train, y_train + 50.0)
    mean, std = base.predict(query)
    shifted_mean, shifted_std = shifted.predict(query)

    np.testing.assert_allclose(shifted_mean, mean + 50.0, atol=1e-8)
    np.testing.assert_allclose(shifted_std, std)
    assert r2_score(y_test + 50.0, shifted_mean[:-1]) > 0.95
    np.testing.assert_allclose(shifted_mean[-1], y_train.mean() + 50.0)


def test_default_prior_mean_stays_zero():
    X_train, y_train, _, _ = make_wave(seed=0)
    model = GaussianProcessRegressor().fit(X_train, y_train + 50.0)
    far_mean, _ = model.predict(np.array([[100.0]]))
    np.testing.assert_allclose(far_mean, 0.0, atol=1e-12)
