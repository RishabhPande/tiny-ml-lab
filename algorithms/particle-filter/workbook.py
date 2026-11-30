"""Particle filter workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import make_straight_track  # noqa: E402


class ParticleFilter:
    """TODO: particle filter for 2D tracking with a velocity state."""

    def __init__(self, n_particles=500, process_noise=0.05,
                 measurement_std=1.0, seed=0):
        if n_particles < 2:
            raise ValueError("n_particles must be at least 2")
        if process_noise < 0:
            raise ValueError("process_noise cannot be negative")
        if measurement_std <= 0:
            raise ValueError("measurement_std must be positive")
        self.n_particles = int(n_particles)
        self.process_noise = float(process_noise)
        self.measurement_std = float(measurement_std)
        self.seed = int(seed)

    def track(self, measurements):
        """TODO: start the cloud on the first measurement with
        widely spread velocities, then for each measurement
        move the particles along their velocities, jitter the
        velocities by the process noise, weight each particle
        by the Gaussian likelihood of the measurement, record
        the weighted mean position, and resample when the
        effective sample size drops below half the cloud.
        Store the final particles in self.particles_ and
        return the estimates."""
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
    tracker = ParticleFilter(
        n_particles=500, process_noise=0.05, measurement_std=1.0, seed=0
    )
    results = [
        _check("track", lambda: tracker.track(measured)),
    ]
    if all(results):
        estimates = tracker.track(measured)
        rmse = float(np.sqrt(np.mean(np.sum((estimates - truth) ** 2, axis=1))))
        print(f"filtered RMSE: {rmse:.3f}")
        print("All parts implemented. Now run: pytest test_particle_filter.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
