"""Tests for the genetic algorithm: with a small mutation
rate the population climbs from random bit strings to the
target pattern, while a mutation rate of one half turns
every child into a coin toss and the best fitness stays
down at the level a random draw would reach.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_genetic_algorithm",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
GeneticAlgorithm = _impl.GeneticAlgorithm
fitness_of = _impl.fitness_of
make_target = _impl.make_target


def test_works():
    """Against a fixed 40-bit target, a random starting
    population of 100 strings has a best fitness below 30,
    and after 100 generations at a mutation rate of 0.01
    the best individual matches at least 39 of the 40 bits.
    The recorded history is non-decreasing at its end
    because the elites carry the best find forward, and
    the final best beats the random start by at least 10.
    """
    target = make_target(n_bits=40, seed=7)
    rng = np.random.default_rng(1)
    start = rng.integers(0, 2, size=(100, 40))
    start_best = int(fitness_of(start, target).max())
    assert start_best < 30

    ga = GeneticAlgorithm(seed=0)
    best = ga.run(target, n_generations=100)

    assert ga.best_fitness_ >= 39
    assert ga.best_fitness_ - start_best >= 10
    assert int(fitness_of(best.reshape(1, -1), target)[0]) == ga.best_fitness_
    assert ga.history_[-1] == ga.best_fitness_
    assert ga.history_[-1] > ga.history_[0]


def test_breaks():
    """With the mutation rate at 0.5, each bit of a child
    flips as often as not, so the child carries almost no
    information about its parents and selection has
    nothing stable to build on. After the same 100
    generations the best fitness stays below 33 of 40,
    the level the best of 100 fresh coin tosses reaches,
    while the same run at a mutation rate of 0.01 reaches
    at least 39. The failure is the destroyed inheritance,
    not the target or the population size.
    """
    target = make_target(n_bits=40, seed=7)

    wild = GeneticAlgorithm(mutation_rate=0.5, seed=0)
    wild.run(target, n_generations=100)
    assert wild.best_fitness_ < 33

    sane = GeneticAlgorithm(mutation_rate=0.01, seed=0)
    sane.run(target, n_generations=100)
    assert sane.best_fitness_ >= 39
    assert sane.best_fitness_ - wild.best_fitness_ >= 6
