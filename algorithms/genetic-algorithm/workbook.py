"""Genetic algorithm workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from impl import fitness_of, make_target  # noqa: E402


class GeneticAlgorithm:
    """TODO: genetic algorithm over bit strings with a fixed target."""

    def __init__(self, n_bits=40, pop_size=100, mutation_rate=0.01,
                 crossover_rate=0.9, tournament_size=3, elite_count=2,
                 seed=0):
        if n_bits < 2:
            raise ValueError("n_bits must be at least 2")
        if pop_size < 2:
            raise ValueError("pop_size must be at least 2")
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be between 0 and 1")
        if tournament_size < 1:
            raise ValueError("tournament_size must be at least 1")
        if elite_count < 0 or elite_count >= pop_size:
            raise ValueError("elite_count must be in [0, pop_size)")
        self.n_bits = int(n_bits)
        self.pop_size = int(pop_size)
        self.mutation_rate = float(mutation_rate)
        self.crossover_rate = float(crossover_rate)
        self.tournament_size = int(tournament_size)
        self.elite_count = int(elite_count)
        self.seed = int(seed)

    def run(self, target, n_generations=100):
        """TODO: start from a random population, then each
        generation record the best fitness, copy the elites
        over unchanged, and fill the rest of the population
        with children: pick each parent by tournament (the
        fittest of a few random draws), swap tails with the
        other parent at one random cut point with the
        crossover probability, then flip each bit with the
        mutation probability. Store the best individual in
        self.best_, its fitness in self.best_fitness_, the
        best fitness per generation in self.history_, and
        the final population in self.population_, and return
        the best individual."""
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
    target = make_target(n_bits=40, seed=7)
    ga = GeneticAlgorithm(seed=0)
    results = [
        _check("run", lambda: ga.run(target, n_generations=100)),
    ]
    if all(results):
        start = int(fitness_of(
            np.random.default_rng(1).integers(0, 2, size=(100, 40)), target
        ).max())
        print(f"best of a random start: {start} of 40, "
              f"evolved best: {ga.best_fitness_} of 40")
        print("All parts implemented. Now run: pytest test_genetic_algorithm.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
