"""Tests for simulated annealing: cooling slowly from a
hot start lets the search climb out of a local minimum
of the Rastrigin function and settle at the global
minimum at 0, while a temperature of zero makes the
search greedy, so it slides into the local minimum near
its start and never leaves.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_simulated_annealing",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
SimulatedAnnealing = _impl.SimulatedAnnealing
rastrigin = _impl.rastrigin


def test_works():
    """From x = 1.8, where the Rastrigin energy is above
    10, annealing from 5.0 down to 0.01 over 20000 steps
    finds a point within 0.25 of the global minimum at 0
    with energy below 0.5. The recorded best energy is
    non-increasing, ends at the stored best energy, and
    the landscape itself checks out: 0 at the origin and
    about 1 at x = 1, the first local trap.
    """
    assert float(rastrigin(0.0)) == 0.0
    assert abs(float(rastrigin(1.0)) - 1.0) < 1e-9
    assert float(rastrigin(1.8)) > 10.0

    sa = SimulatedAnnealing(seed=0)
    best = sa.run(1.8, n_steps=20000)

    assert abs(best) < 0.25
    assert sa.best_energy_ < 0.5
    assert abs(float(rastrigin(best)) - sa.best_energy_) < 1e-9
    assert sa.history_[-1] == sa.best_energy_
    assert all(
        later <= earlier + 1e-12
        for earlier, later in zip(sa.history_, sa.history_[1:])
    )


def test_breaks():
    """With the temperature held at 0, no uphill step is
    ever accepted, so the search is greedy descent: from
    the same start at 1.8 it slides into the local
    minimum near x = 2 and stays, ending more than 1.5
    away from the global minimum with energy above 3,
    while the annealed run from the same start gets below
    0.5. The failure is the missing heat, not the
    landscape or the step size, which are identical in
    both runs.
    """
    greedy = SimulatedAnnealing(initial_temp=0.0, final_temp=0.0, seed=0)
    greedy.run(1.8, n_steps=20000)
    assert abs(greedy.best_x_) > 1.5
    assert greedy.best_energy_ > 3.0

    sa = SimulatedAnnealing(seed=0)
    sa.run(1.8, n_steps=20000)
    assert sa.best_energy_ < 0.5
    assert greedy.best_energy_ - sa.best_energy_ > 3.0
