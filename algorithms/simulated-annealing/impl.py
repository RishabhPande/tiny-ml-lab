"""Simulated annealing: search a bumpy landscape by
sometimes accepting a worse point, less and less often
as the temperature cools.

The test landscape is the one-dimensional Rastrigin
function, x squared plus 10 times (1 - cos(2 pi x)). It
has one global minimum, value 0 at x = 0, and a row of
local minima near every whole number, each one a trap for
a search that only ever moves downhill. Annealing starts
hot: a proposed step is accepted whenever it goes
downhill, and with probability exp(-delta / T) when it
goes uphill, so early on the search can climb out of a
trap and wander. The temperature falls geometrically
from its starting value to its final value over the run,
so late steps are almost all downhill and the search
settles into the best basin it found. Cool too fast, or
start at zero temperature, and the search is just greedy
descent: from a start near x = 1.8 it slides into the
local minimum near x = 2 and stays, with an energy of
about 4 against the 0 it could have had (numpy only).
Run: python algorithms/simulated-annealing/impl.py
"""

import numpy as np


def rastrigin(x):
    """One-dimensional Rastrigin function at x.

    Returns x squared plus 10 times (1 - cos(2 pi x)).
    The global minimum is 0 at x = 0, and there is a
    local minimum near every whole number. Accepts a
    scalar or an array.
    """
    x = np.asarray(x, dtype=float)
    return x ** 2 + 10.0 * (1.0 - np.cos(2.0 * np.pi * x))


class SimulatedAnnealing:
    """Simulated annealing on the Rastrigin landscape.

    Each step proposes a point a Gaussian step away from
    the current point, with width step_size, and rejects
    proposals outside the bounds. A downhill proposal is
    always accepted; an uphill one is accepted with
    probability exp(-delta / T), where T falls
    geometrically from initial_temp to final_temp over
    the run. A starting temperature of 0 is allowed and
    means greedy descent: no uphill step is ever taken.
    All random draws use seed, so runs repeat.
    """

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

    def temperature(self, step, n_steps):
        """Temperature at a step: geometric from start to final.

        With an initial temperature of 0 every step is at
        0. At step 0 the value is initial_temp, and by the
        last step it has reached final_temp.
        """
        if self.initial_temp == 0.0:
            return 0.0
        if n_steps <= 1:
            return self.final_temp
        frac = step / (n_steps - 1)
        ratio = self.final_temp / self.initial_temp
        return self.initial_temp * ratio ** frac

    def run(self, x0, n_steps=20000):
        """Anneal from x0 for n_steps proposals.

        Returns the best point found, and stores it in
        self.best_x_, its energy in self.best_energy_,
        the final point in self.x_, its energy in
        self.energy_, and the best energy seen after each
        step in self.history_.
        """
        low, high = self.bounds
        if not low <= x0 <= high:
            raise ValueError("x0 must lie inside bounds")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        rng = np.random.default_rng(self.seed)
        x = float(x0)
        energy = float(rastrigin(x))
        best_x, best_energy = x, energy
        history = []
        for step in range(n_steps):
            temp = self.temperature(step, n_steps)
            proposal = x + rng.normal(0.0, self.step_size)
            if low <= proposal <= high:
                prop_energy = float(rastrigin(proposal))
                delta = prop_energy - energy
                if delta <= 0.0 or (
                    temp > 0.0 and rng.random() < np.exp(-delta / temp)
                ):
                    x, energy = float(proposal), prop_energy
                    if energy < best_energy:
                        best_x, best_energy = x, energy
            history.append(best_energy)
        self.x_ = x
        self.energy_ = energy
        self.best_x_ = best_x
        self.best_energy_ = best_energy
        self.history_ = history
        return self.best_x_


if __name__ == "__main__":
    start = 1.8
    print("Simulated annealing on the 1D Rastrigin function (seed 0)")
    print(f"start x = {start}, energy = {float(rastrigin(start)):.3f}")
    print("global minimum is energy 0 at x = 0")

    sa = SimulatedAnnealing(seed=0)
    best = sa.run(start, n_steps=20000)
    print(f"\nannealed from 5.0 down to 0.01 over 20000 steps:")
    print(f"best x = {best:.4f}, best energy = {sa.best_energy_:.4f}")
    print("the hot start climbs out of the local trap and cools into the middle")

    print("\nSame start with the temperature held at 0 (greedy descent)")
    greedy = SimulatedAnnealing(initial_temp=0.0, final_temp=0.0, seed=0)
    greedy.run(start, n_steps=20000)
    print(f"best x = {greedy.best_x_:.4f}, best energy = {greedy.best_energy_:.4f}")
    print("no uphill step is ever accepted, so the search")
    print("settles in the first local minimum it slides into")
