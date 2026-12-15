"""Gradient descent: learn by walking downhill on the loss

Day 1 fit a line in one closed-form step. Most models have no
closed form, so they learn the way this file does: start from
a guess, work out which way the loss slopes at that guess,
the gradient, and take a small step the other way. Repeat.
For a linear model on mean squared error the gradient has a
simple shape: the average of the errors, weighted by the
features. With a sensible step size, called the learning
rate, each step lowers the loss, the steps get smaller as
the slope flattens near the bottom, and the weights settle
close to the true ones that made the data. The whole method
hangs on that one step size, and the break here is not
subtle. Make the learning rate too large and each step
overshoots the bottom and lands higher up the far wall than
it started. The next gradient points back, bigger, and the
next step overshoots by more. Instead of settling, the loss
grows at every step, quickly past any number the data could
explain, until the weights are worthless. Same data, same
gradient, same code: a step of 0.1 walks to the answer, a
step of 1.5 walks away from it faster and faster (numpy
only).
Run: python algorithms/gradient-descent/impl.py
"""

import numpy as np


def make_data(n=200, seed=0):
    """Return (X, y, true_weights, true_intercept) made synthetically.

    Two plain normal features, a true line with weights 2 and
    -3 and intercept 1.5, and a little noise on top, so the
    right answer is known before any fitting starts.
    """
    rng = np.random.default_rng(int(seed))
    X = rng.normal(size=(int(n), 2))
    true_weights = np.array([2.0, -3.0])
    true_intercept = 1.5
    y = X @ true_weights + true_intercept
    y = y + rng.normal(scale=0.1, size=int(n))
    return X, y, true_weights, true_intercept


def _validate(X, y, lr, epochs):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.size == 0:
        raise ValueError("X must be a non-empty 2D array")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be 1D and match the rows of X")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must be finite")
    if not np.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError("lr must be positive and finite")
    if int(epochs) <= 0:
        raise ValueError("epochs must be positive")
    return X, y, float(lr), int(epochs)


def gradient_descent(X, y, lr=0.1, epochs=500):
    """Fit a linear model by full-batch gradient descent.

    Returns (weights, intercept, losses), where losses holds
    the mean squared error after every epoch, starting from
    the loss at the all-zero guess. Each epoch works out the
    gradient of the loss at the current weights and steps
    against it by lr. Nothing stops a bad lr from diverging:
    the losses record that too, growing instead of shrinking.
    """
    X, y, lr, epochs = _validate(X, y, lr, epochs)
    n, d = X.shape
    weights = np.zeros(d, dtype=float)
    intercept = 0.0
    losses = []
    errors = y - (X @ weights + intercept)
    losses.append(float(np.mean(errors ** 2)))
    for _ in range(epochs):
        errors = (X @ weights + intercept) - y
        grad_w = (2.0 / n) * (X.T @ errors)
        grad_b = (2.0 / n) * float(np.sum(errors))
        weights = weights - lr * grad_w
        intercept = intercept - lr * grad_b
        errors = y - (X @ weights + intercept)
        losses.append(float(np.mean(errors ** 2)))
    return weights, intercept, np.array(losses)


def predict(X, weights, intercept):
    """Return the linear model's predictions for rows of X."""
    X = np.asarray(X, dtype=float)
    weights = np.asarray(weights, dtype=float)
    return X @ weights + float(intercept)


if __name__ == "__main__":
    X, y, true_w, true_b = make_data()
    weights, intercept, losses = gradient_descent(X, y, lr=0.1,
                                                  epochs=500)
    print("Synthetic line: true weights 2, -3, intercept 1.5")
    print(f"loss at the zero guess {losses[0]:.3f}")
    print(f"loss after 500 steps at lr 0.1: {losses[-1]:.5f}")
    print(f"learned weights {np.round(weights, 3).tolist()}, "
          f"intercept {intercept:.3f}")
    print("close to the true weights, because each step was")
    print("small enough to land lower than the last")

    _, _, wild = gradient_descent(X, y, lr=1.5, epochs=30)
    print("\nSame data, same code, learning rate 1.5")
    print(f"loss after 30 steps: {wild[-1]:.3e}")
    print(f"that is {wild[-1] / wild[0]:.3e} times the starting loss")
    print("each step overshoots the bottom and lands higher up")
    print("the far wall, so the gradient grows, the next step")
    print("overshoots by more, and the walk runs away from the")
    print("answer instead of toward it")
