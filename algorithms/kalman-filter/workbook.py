"""Kalman filter workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import make_straight_track  # noqa: E402


class KalmanFilter:
    """TODO: constant-velocity Kalman filter for 2D tracking."""

    def __init__(self, process_noise=0.01, measurement_noise=1.0):
        if process_noise < 0:
            raise ValueError("process_noise cannot be negative")
        if measurement_noise <= 0:
            raise ValueError("measurement_noise must be positive")
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)

    def track(self, measurements):
        """TODO: start the state at the first measurement with
        zero velocity and a large covariance, then for each
        measurement predict with the constant-velocity
        transition, add the process noise covariance, compute
        the Kalman gain, and correct the state and covariance.
        Store the states in self.states_ and return the
        position columns."""
        raise NotImplementedError("TODO: implement track")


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
    truth, measured = make_straight_track(seed=0)
    tracker = KalmanFilter(process_noise=0.01, measurement_noise=1.0)
    results = [
        _check("track", lambda: tracker.track(measured)),
    ]
    if all(results):
        filtered = tracker.track(measured)
        rmse = float(np.sqrt(np.mean(np.sum((filtered - truth) ** 2, axis=1))))
        print(f"filtered RMSE: {rmse:.3f}")
        print("All parts implemented. Now run: pytest test_kalman_filter.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
