"""Gradient descent workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


def make_data(n=200, seed=0):
    """Synthetic line data with known true weights."""
    rng = np.random.default_rng(int(seed))
    X = rng.normal(size=(int(n), 2))
    true_weights = np.array([2.0, -3.0])
    true_intercept = 1.5
    y = X @ true_weights + true_intercept
    y = y + rng.normal(scale=0.1, size=int(n))
    return X, y, true_weights, true_intercept


def gradient_descent(X, y, lr=0.1, epochs=500):
    """TODO: start the weights at zero and the intercept at
    0. Each epoch, work out the errors at the current guess,
    then the gradient of the mean squared error for the
    weights, (2/n) times X transposed times the errors, and
    for the intercept, (2/n) times the sum of the errors.
    Step both against their gradient by lr, and record the
    loss after each epoch. Return the weights, the
    intercept, and the array of losses, starting with the
    loss at the zero guess."""
    raise NotImplementedError("TODO: implement gradient_descent")


def _check(name, fn):
    try:
        fn()
    except NotImplementedError:
        print(f"[TODO] {name} is not implemented yet")
        return False
    except Exception as exc:  # noqa: BLE001 - workbook feedback, not a test
        print(f"[ERROR] {name} raised {type(exc).__name__}: {exc}")
        return False
    print(f"[OK] {name} runs")
    return True


if __name__ == "__main__":
    holder = {}

    def _fit():
        X, y, _, _ = make_data()
        holder["out"] = gradient_descent(X, y, lr=0.1, epochs=500)

    def _values():
        if "out" not in holder:
            raise NotImplementedError(
                "TODO: implement gradient_descent first")
        weights, intercept, losses = holder["out"]
        if not np.allclose(weights, [2.0, -3.0], atol=0.05):
            raise AssertionError("weights should sit near 2, -3")
        if abs(float(intercept) - 1.5) >= 0.05:
            raise AssertionError("intercept should sit near 1.5")
        if not losses[-1] < 0.02:
            raise AssertionError("final loss should be under 0.02")

    results = [
        _check("gradient_descent", _fit),
        _check("learned weights match the true line", _values),
    ]
    if all(results):
        print("All parts implemented. Now run: "
              "pytest test_gradient-descent.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
