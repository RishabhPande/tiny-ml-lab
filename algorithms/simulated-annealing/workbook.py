"""Simulated annealing workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import rastrigin  # noqa: E402


class SimulatedAnnealing:
    """TODO: simulated annealing on the Rastrigin landscape."""

    def __init__(self, initial_temp=5.0, final_temp=0.01,
                 step_size=0.2, bounds=(-5.12, 5.12), seed=0):
        if initial_temp < 0.0:
            raise ValueError("initial_temp must be at least 0")
        if final_temp < 0.0 or final_temp > initial_temp:
            raise ValueError("final_temp must be in [0, initial_temp]")
        if step_size <= 0.0:
            raise ValueError("step_size must be positive")
        low, high = bounds
        if not low < high:
            raise ValueError("bounds must be a (low, high) pair with low < high")
        self.initial_temp = float(initial_temp)
        self.final_temp = float(final_temp)
        self.step_size = float(step_size)
        self.bounds = (float(low), float(high))
        self.seed = int(seed)

    def run(self, x0, n_steps=20000):
        """TODO: start at x0, then repeat: work out the
        temperature for this step (geometric from
        initial_temp down to final_temp, and 0 throughout
        when initial_temp is 0), propose a point a Gaussian
        step of width step_size away, skip it if it falls
        outside the bounds, accept it if it goes downhill,
        and accept an uphill step with probability
        exp(-delta / T) when T is above 0. Track the best
        point seen in self.best_x_ and self.best_energy_,
        the final point in self.x_ and self.energy_, and
        the best energy after each step in self.history_,
        and return the best point."""
        raise NotImplementedError("TODO: implement run")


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
    sa = SimulatedAnnealing(seed=0)
    results = [
        _check("run", lambda: sa.run(1.8, n_steps=20000)),
    ]
    if all(results):
        print(f"start energy at 1.8: {float(rastrigin(1.8)):.3f}, "
              f"annealed best: x = {sa.best_x_:.4f}, "
              f"energy = {sa.best_energy_:.4f}")
        print("All parts implemented. Now run: pytest test_simulated_annealing.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
