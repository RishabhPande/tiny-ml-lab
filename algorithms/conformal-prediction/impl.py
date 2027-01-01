"""Conformal Prediction: prediction intervals with a
coverage promise, split conformal regression edition

A point prediction says what a value will probably be.
An interval says where it will land, and conformal
prediction is a way to build intervals that come with a
promise: pick a miscoverage rate, say 10 percent, and
the interval covers the true value at least 90 percent
of the time, whatever the model and whatever the data
distribution, as long as the future looks like the past.
The recipe for regression is plain. Fit any model on a
training split. On a separate calibration split the
model never trained on, collect the absolute residuals.
Take a high quantile of those residuals, with a small
finite sample correction, and report every new
prediction plus or minus that number. The code below
fits a straight line on synthetic data, calibrates on
400 held out points, and covers 92.7 percent of 2000
fresh points at a 90 percent target. The break is the
fine print in the promise: calibration and future data
must be exchangeable, two draws from the same process.
Shift the process and the promise is void. Here the
same line, the same calibrated width, is scored on
points from a range where the true curve bends away
from the line, and coverage falls to 20.9 percent. The
interval did not get worse at its job; the world it was
calibrated on stopped being the world it is used in
(numpy only).
Run: python algorithms/conformal-prediction/impl.py
"""

import numpy as np


class SplitConformalRegressor:
    """A line wrapped in a calibrated prediction interval.

    Fit stores the least squares line. Calibrate stores
    one number, the interval half width: a corrected
    high quantile of the absolute residuals on data the
    fit never saw. Predict interval then returns the
    line's prediction plus or minus that width, the same
    width for every point, which is the honest price of
    a promise that does not ask the model how sure it
    feels.
    """

    def __init__(self, alpha=0.10):
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = float(alpha)
        self.coef_ = None
        self.half_width_ = None

    def fit(self, x, y):
        """Fit the least squares line on the training split."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        design = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        self.coef_ = coef
        return self

    def predict(self, x):
        """Return the line's point prediction."""
        if self.coef_ is None:
            raise RuntimeError("call fit before predict")
        x = np.asarray(x, dtype=float)
        return self.coef_[0] * x + self.coef_[1]

    def calibrate(self, x, y):
        """Set the half width from calibration residuals.

        The half width is the sorted absolute residual at
        rank ceil((n + 1) * (1 - alpha)). The plus one is
        the finite sample correction that turns a plain
        quantile into the conformal promise: at least
        1 - alpha coverage on future points drawn the same
        way as the calibration points. When that rank is
        past n, too few calibration points exist to keep
        the promise with any finite width, so the half
        width is infinite.
        """
        y = np.asarray(y, dtype=float)
        residuals = np.abs(y - self.predict(x))
        n = len(residuals)
        rank = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        if rank > n:
            self.half_width_ = float("inf")
        else:
            self.half_width_ = float(np.sort(residuals)[rank - 1])
        return self

    def predict_interval(self, x):
        """Return (lower, upper) bounds for each point."""
        if self.half_width_ is None:
            raise RuntimeError("call calibrate before predict_interval")
        center = self.predict(x)
        return center - self.half_width_, center + self.half_width_

    def coverage(self, x, y):
        """Return the share of true values inside the interval."""
        y = np.asarray(y, dtype=float)
        lower, upper = self.predict_interval(x)
        return float(np.mean((y >= lower) & (y <= upper)))


def make_data():
    """Return train, calibration, test, and shifted splits.

    One generator with a fixed seed fills the splits in a
    fixed order, so every run sees the same numbers. The
    first three splits come from one process: x uniform
    on 0 to 5, y is 2x plus noise with spread 0.5. The
    shifted split comes from a different process: x
    uniform on 5 to 10, and past x equal to 5 the truth
    bends upward, gaining 0.8 times (x - 5) squared on
    top of the same 2x line and the same noise. Nothing
    is downloaded; every value is drawn here.
    """
    rng = np.random.default_rng(42)

    def draw(n, lo, hi, bend):
        x = rng.uniform(lo, hi, size=n)
        lift = bend * np.clip(x - 5.0, 0.0, None) ** 2
        y = 2.0 * x + lift + rng.normal(0.0, 0.5, size=n)
        return x, y

    train = draw(400, 0.0, 5.0, 0.0)
    calibration = draw(400, 0.0, 5.0, 0.0)
    test = draw(2000, 0.0, 5.0, 0.0)
    shifted = draw(2000, 5.0, 10.0, 0.8)
    return train, calibration, test, shifted


if __name__ == "__main__":
    train, calibration, test, shifted = make_data()
    print("Synthetic data: y = 2x plus noise, x in 0 to 5")
    print("400 train, 400 calibration, 2000 test points")

    model = SplitConformalRegressor(alpha=0.10)
    model.fit(*train)
    model.calibrate(*calibration)
    slope, intercept = model.coef_
    print(f"fitted line: slope {slope:.3f}, intercept {intercept:.3f}")
    print(f"calibrated half width: {model.half_width_:.3f} "
          f"at a 90 percent target")

    held_out = model.coverage(*test)
    print(f"coverage on fresh points from the same process: "
          f"{held_out:.3f}")
    print("the promise holds: at least 0.90, give or take noise")

    moved = model.coverage(*shifted)
    print("\nshifted points: x in 5 to 10, the truth bends upward")
    print(f"coverage on the shifted points: {moved:.3f}")
    print("same line, same width, and the promise is void:")
    print("conformal coverage is a promise about a process,")
    print("not about a model, and it dies when the process moves")
