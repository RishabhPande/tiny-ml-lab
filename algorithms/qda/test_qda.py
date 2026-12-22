"""Tests for QDA: it separates classes that share a mean and
differ in spread, and it falls apart when each class covariance
must be estimated from a handful of points in many dimensions."""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_qda", os.path.join(os.path.dirname(__file__), "impl.py")
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
QDA = _impl.QDA
make_same_mean = _impl.make_same_mean
make_tiny_sample = _impl.make_tiny_sample


def test_works():
    """On same-mean data where the classes differ only in spread,
    QDA gets high accuracy, because its per-class covariances pick
    up the spread difference that a shared-covariance method and
    any straight boundary miss."""
    X, y = make_same_mean(seed=0)
    model = QDA().fit(X, y)

    acc = model.score(X, y)
    assert acc > 0.85

    traces = [float(np.trace(c)) for c in model.covs_]
    assert traces[1] > 10.0 * traces[0]
    assert model.means_.shape == (2, X.shape[1])
    assert abs(float(np.sum(model.priors_)) - 1.0) < 1e-9


def test_breaks():
    """With 10 training points per class in 10 dimensions, QDA
    fits its training set perfectly and then scores near chance
    on a large test set drawn from the same distribution. The
    failure is estimation, not the data: the same setup trained
    on many more points per class generalizes far better."""
    X_train, y_train, X_test, y_test = make_tiny_sample(seed=0)
    model = QDA().fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    assert train_acc > 0.95
    assert test_acc < 0.65
    assert train_acc > test_acc + 0.30

    X_big, y_big, _, _ = make_tiny_sample(seed=0, n_train=400, n_test=10)
    big = QDA().fit(X_big, y_big)
    big_test_acc = big.score(X_test, y_test)
    assert big_test_acc > test_acc + 0.15


def test_log_posterior_uses_narrow_axis_of_positive_definite_covariance():
    # The classes differ only along an axis whose variance is roughly
    # 1e-16 times the largest variance. It still separates the classes.
    grid = np.array([[-1e8, -1.0], [-1e8, 1.0], [1e8, -1.0], [1e8, 1.0]])
    X = np.vstack([grid, grid + [0.0, 4.0]])
    model = QDA(reg=0).fit(X, np.repeat([0, 1], 4))
    query = np.array([[0.0, 0.0], [0.0, 4.0], [0.0, 2.0]])
    delta = query[:, 1, None] - np.array([0.0, 4.0])
    base = -0.5 * np.log(16e16 / 9) - np.log(2.0)
    np.testing.assert_allclose(model.log_posterior(query), base - 0.5 * delta**2 / (4 / 3))
    np.testing.assert_array_equal(model.predict(query[:2]), [0, 1])


def test_singular_class_covariance_still_gets_a_ridge():
    model = QDA(reg=0).fit([[0, 0], [2, 0], [10, 0], [12, 0]], [0, 0, 1, 1])
    assert np.isfinite(model.log_posterior([[1, 0], [11, 0]])).all()
    np.testing.assert_array_equal(model.predict([[1, 0], [11, 0]]), [0, 1])
