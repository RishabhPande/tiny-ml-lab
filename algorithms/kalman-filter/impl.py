"""Kalman filter: track a moving target by blending a
motion model with noisy measurements, one step at a time.

The state is position plus velocity in 2D. Each step first
predicts: the position advances by the velocity, and the
uncertainty grows by the process noise, which says how much
the motion itself can change between steps. Then it corrects:
the new measurement is compared with the prediction, and the
state moves toward the measurement by the Kalman gain, which
is large when the prediction is uncertain and small when the
measurements are the noisy ones. Neither source is trusted
on its own, and the balance between them is the whole game.
Set the process noise near zero and the filter all but stops
believing that the velocity can change, so when the target
makes a sharp turn the estimate keeps sailing along the old
heading and takes a very long time to come back (numpy only).
Run: python algorithms/kalman-filter/impl.py
"""

import numpy as np


def make_straight_track(seed=0, n_steps=60, measurement_std=1.0):
    """A target moving in a straight line at a steady pace.

    The target starts at (0, 2) and moves by (0.5, 0.2) each
    step. Measurements are the true positions plus Gaussian
    noise. Returns (true_positions, measurements).
    """
    rng = np.random.default_rng(seed)
    steps = np.arange(n_steps, dtype=float)
    true_positions = np.column_stack(
        [0.5 * steps, 2.0 + 0.2 * steps]
    )
    measurements = true_positions + rng.normal(
        scale=measurement_std, size=true_positions.shape
    )
    return true_positions, measurements


def make_turning_track(seed=0, n_steps=60, measurement_std=0.5):
    """A target that runs east, then turns sharply north.

    The target starts at (0, 0), moves by (1, 0) for the first
    30 steps, then by (0, 1) for the rest. Measurements are
    the true positions plus Gaussian noise. Returns
    (true_positions, measurements).
    """
    rng = np.random.default_rng(seed)
    positions = [np.array([0.0, 0.0])]
    velocity = np.array([1.0, 0.0])
    for step in range(1, n_steps):
        if step == 30:
            velocity = np.array([0.0, 1.0])
        positions.append(positions[-1] + velocity)
    true_positions = np.array(positions)
    measurements = true_positions + rng.normal(
        scale=measurement_std, size=true_positions.shape
    )
    return true_positions, measurements


class KalmanFilter:
    """Constant-velocity Kalman filter for 2D tracking.

    The state is (x, y, vx, vy). process_noise scales the
    covariance added at each prediction step: it is the
    filter's belief about how much the velocity can change
    per step. measurement_noise is the variance of each
    position measurement. A small process noise makes a
    smooth, confident tracker that cannot follow a turn; a
    larger one follows turns but lets more noise through.
    """

    def __init__(self, process_noise=0.01, measurement_noise=1.0):
        if process_noise < 0:
            raise ValueError("process_noise cannot be negative")
        if measurement_noise <= 0:
            raise ValueError("measurement_noise must be positive")
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)

    def track(self, measurements):
        """Run the filter over a (n, 2) array of measurements.

        Returns the filtered positions as an (n, 2) array and
        stores the full states in self.states_, so the last
        two columns hold the velocity estimates.
        """
        Z = np.asarray(measurements, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != 2:
            raise ValueError("measurements must be an (n, 2) array")
        if Z.shape[0] == 0:
            self.states_ = np.empty((0, 4), dtype=float)
            return self.states_[:, :2]
        # Constant-velocity transition and position readout.
        F = np.array(
            [[1.0, 0.0, 1.0, 0.0],
             [0.0, 1.0, 0.0, 1.0],
             [0.0, 0.0, 1.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]]
        )
        H = np.array(
            [[1.0, 0.0, 0.0, 0.0],
             [0.0, 1.0, 0.0, 0.0]]
        )
        # White-noise acceleration covariance for dt = 1.
        q = self.process_noise
        Q = q * np.array(
            [[0.25, 0.0, 0.5, 0.0],
             [0.0, 0.25, 0.0, 0.5],
             [0.5, 0.0, 1.0, 0.0],
             [0.0, 0.5, 0.0, 1.0]]
        )
        R = self.measurement_noise * np.eye(2)

        state = np.array([Z[0, 0], Z[0, 1], 0.0, 0.0])
        cov = np.eye(4) * 10.0
        states = []
        for z in Z:
            # Predict: move along the velocity, grow uncertainty.
            state = F @ state
            cov = F @ cov @ F.T + Q
            # Correct: blend the measurement in by the gain.
            S = H @ cov @ H.T + R
            gain = cov @ H.T @ np.linalg.inv(S)
            state = state + gain @ (z - H @ state)
            cov = (np.eye(4) - gain @ H) @ cov
            states.append(state.copy())
        self.states_ = np.array(states)
        return self.states_[:, :2]


def _rmse(estimates, truth):
    return float(np.sqrt(np.mean(np.sum((estimates - truth) ** 2, axis=1))))


if __name__ == "__main__":
    truth, measured = make_straight_track(seed=0)
    raw_rmse = _rmse(measured, truth)
    tracker = KalmanFilter(process_noise=0.01, measurement_noise=1.0)
    filtered = tracker.track(measured)
    print("Kalman filter on a straight track, noisy measurements (seed 0)")
    print(f"raw measurement RMSE: {raw_rmse:.3f}")
    print(f"filtered RMSE:        {_rmse(filtered, truth):.3f}")
    vx, vy = tracker.states_[-10:, 2].mean(), tracker.states_[-10:, 3].mean()
    print(f"velocity estimate (last 10 steps averaged): ({vx:.2f}, {vy:.2f}), true (0.50, 0.20)")
    print("the filter averages the noise away instead of chasing it")

    print("\nKalman filter on a target that turns sharply north at step 30")
    truth, measured = make_turning_track(seed=0)
    frozen = KalmanFilter(process_noise=1e-6, measurement_noise=0.25)
    frozen_est = frozen.track(measured)
    tuned = KalmanFilter(process_noise=0.1, measurement_noise=0.25)
    tuned_est = tuned.track(measured)
    frozen_err = np.sqrt(np.sum((frozen_est - truth) ** 2, axis=1))
    tuned_err = np.sqrt(np.sum((tuned_est - truth) ** 2, axis=1))
    print(f"near-frozen model, mean error after the turn: {frozen_err[32:45].mean():.3f}")
    print(f"tuned model,       mean error after the turn: {tuned_err[32:45].mean():.3f}")
    print("a filter that cannot believe the velocity changed")
    print("keeps sailing east long after the target went north")
