"""Tests for gradient-descent: a learning rate of 0.1 walks a
linear model to the true weights and the loss falls at every
step, but a learning rate of 1.5 overshoots the bottom every
time, so the loss grows instead of shrinking and the walk
runs away from the answer.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_gradient_descent",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
gradient_descent = _impl.gradient_descent
make_data = _impl.make_data
predict = _impl.predict


def test_works():
    """Gradient descent recovers the true weights closely."""
    X, y, true_w, true_b = make_data()
    weights, intercept, losses = gradient_descent(X, y, lr=0.1,
                                                  epochs=500)

    # The learned weights land close to the ones that made
    # the data, and the loss falls from about the size of y
    # itself to about the noise level, 0.1 squared.
    assert np.allclose(weights, true_w, atol=0.05)
    assert abs(float(intercept) - true_b) < 0.05
    assert losses[-1] < 0.02
    assert losses[-1] < losses[0] / 100.0

    # At a good learning rate the loss falls strictly while
    # it is still well above the floor, and it never rises:
    # later steps sit flat only because the loss has reached
    # the noise level and stops moving at this precision.
    assert np.all(np.diff(losses[:100]) < 0.0)
    assert np.all(np.diff(losses) <= 1e-8)

    # Predictions on fresh data from the same line track it.
    rng = np.random.default_rng(7)
    X_new = rng.normal(size=(50, 2))
    y_new = X_new @ true_w + true_b
    errors = predict(X_new, weights, intercept) - y_new
    assert float(np.mean(errors ** 2)) < 0.02


def test_breaks():
    """A learning rate of 1.5 diverges instead of learning.

    Each step overshoots the bottom of the loss bowl and
    lands higher up the far wall than it started. The
    gradient there is bigger and points back, so the next
    step overshoots by even more. After only 30 steps the
    loss is many orders of magnitude above where it started,
    and the weights are nowhere near the true ones. The same
    code at a learning rate of 0.1 reaches the true weights,
    so the failure is the step size, not the gradient.
    """
    X, y, true_w, _ = make_data()
    weights, _, losses = gradient_descent(X, y, lr=1.5,
                                          epochs=30)
    assert losses[-1] > losses[0] * 1e6
    assert not np.allclose(weights, true_w, atol=0.5)

    good_w, _, good_losses = gradient_descent(X, y, lr=0.1,
                                              epochs=500)
    assert np.allclose(good_w, true_w, atol=0.05)
    assert good_losses[-1] < 0.02


def test_step_size_tradeoff():
    """Too small crawls, and the zero guess loss is recorded."""
    X, y, true_w, _ = make_data()
    _, _, losses = gradient_descent(X, y, lr=0.1, epochs=500)
    assert len(losses) == 501

    # A learning rate a hundred times smaller is stable but
    # barely moves in the same number of steps: its final
    # loss is still far above the one the normal rate reaches.
    _, _, slow = gradient_descent(X, y, lr=0.001, epochs=500)
    assert slow[-1] > losses[-1] * 10.0
    assert slow[-1] < slow[0]


def test_reproducible_and_validated():
    """Same data, same result, and bad inputs are refused."""
    X, y, _, _ = make_data()
    first = gradient_descent(X, y, epochs=50)
    second = gradient_descent(X, y, epochs=50)
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]

    for bad in (
        lambda: gradient_descent(X, y, lr=0.0),
        lambda: gradient_descent(X, y, lr=-0.1),
        lambda: gradient_descent(X, y, lr=float("inf")),
        lambda: gradient_descent(X, y, epochs=0),
        lambda: gradient_descent(X, y[:-1]),
        lambda: gradient_descent(X.ravel(), y),
        lambda: gradient_descent([[float("nan"), 1.0]] * 4,
                                 [1.0, 2.0, 3.0, 4.0]),
        lambda: gradient_descent(X, np.full(y.shape, np.inf)),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
