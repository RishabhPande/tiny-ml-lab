"""Conformal Prediction workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


class SplitConformalRegressor:
    """A line wrapped in a calibrated interval, with TODO bodies."""

    def __init__(self, alpha=0.10):
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = float(alpha)
        self.coef_ = None
        self.half_width_ = None

    def fit(self, x, y):
        """TODO: fit the least squares line of y on x, with
        an intercept column, and store the coefficients."""
        raise NotImplementedError("TODO: implement fit")

    def predict(self, x):
        """Return the line's point prediction."""
        if self.coef_ is None:
            raise RuntimeError("call fit before predict")
        x = np.asarray(x, dtype=float)
        return self.coef_[0] * x + self.coef_[1]

    def calibrate(self, x, y):
        """TODO: take the absolute residuals of the line on
        the calibration split, sort them, and store the one
        at rank ceil((n + 1) * (1 - alpha)), infinite past n,
        counting ranks from 1."""
        raise NotImplementedError("TODO: implement calibrate")

    def predict_interval(self, x):
        """TODO: return the point prediction minus and plus
        the calibrated half width."""
        raise NotImplementedError("TODO: implement predict_interval")

    def coverage(self, x, y):
        """Return the share of true values inside the interval."""
        y = np.asarray(y, dtype=float)
        lower, upper = self.predict_interval(x)
        return float(np.mean((y >= lower) & (y <= upper)))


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
    rng = np.random.default_rng(42)

    def draw(n, lo, hi):
        x = rng.uniform(lo, hi, size=n)
        y = 2.0 * x + rng.normal(0.0, 0.5, size=n)
        return x, y

    train = draw(400, 0.0, 5.0)
    calibration = draw(400, 0.0, 5.0)
    test = draw(2000, 0.0, 5.0)
    holder = {}

    def _fit():
        model = SplitConformalRegressor(alpha=0.10)
        model.fit(*train)
        holder["model"] = model
        slope, intercept = model.coef_
        if not abs(float(slope) - 2.0) < 0.15:
            raise AssertionError("the fitted slope should land near 2")

    def _width():
        if "model" not in holder:
            raise NotImplementedError("TODO: implement fit first")
        model = holder["model"]
        model.calibrate(*calibration)
        if not 0.7 < model.half_width_ < 1.1:
            raise AssertionError(
                "the half width should land near 0.9 for this noise")

    def _cover():
        if "model" not in holder:
            raise NotImplementedError("TODO: implement fit first")
        cov = holder["model"].coverage(*test)
        if not 0.90 <= cov <= 0.96:
            raise AssertionError(
                "coverage on fresh points should keep the 0.90 promise")

    results = [
        _check("fit finds the line", _fit),
        _check("calibrate sets a sane half width", _width),
        _check("intervals keep the coverage promise", _cover),
    ]
    if all(results):
        print("Self-check OK. Now peek at impl.py and compare.")
    else:
        print("Keep going: fill the TODOs above and run again.")
