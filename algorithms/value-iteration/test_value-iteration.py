"""Tests for value-iteration: with a discount of 0.9 it finds
the exact hand-checkable values of a small corridor and the
optimal path across a grid with a pit, but with a discount of
0 it cannot see past the next step, so its greedy policy sits
still two steps away from a goal it values correctly up close.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_value_iteration",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
value_iteration = _impl.value_iteration
follow_policy = _impl.follow_policy
corridor = _impl.corridor
demo_grid = _impl.demo_grid


def test_works():
    """Value iteration matches the hand-computed corridor values."""
    rewards, terminals = corridor()
    values, policy, sweeps = value_iteration(rewards, terminals, gamma=0.9)

    # Entering the goal pays 1, so the cell next to it is worth
    # 1, the next one back 0.9, and the far end 0.9 squared.
    assert np.allclose(values, [[0.81, 0.9, 1.0, 0.0]], atol=1e-8)
    # Right is action 3, and it is optimal in every live cell.
    assert policy.tolist() == [[3, 3, 3, -1]]
    assert 1 <= sweeps <= 10

    # On the demo grid the greedy policy reaches the goal in
    # the Manhattan distance of 6 moves and never enters the pit.
    rewards, terminals = demo_grid()
    values, policy, _ = value_iteration(rewards, terminals, gamma=0.9)
    path = follow_policy((0, 0), policy, terminals)
    assert path[-1] == (3, 3)
    assert len(path) - 1 == 6
    assert (3, 2) not in path
    assert abs(float(values[2, 3]) - 1.0) < 1e-8
    assert abs(float(values[0, 0]) - 0.9 ** 5) < 1e-8


def test_breaks():
    """A discount of zero makes the planner blind past one step.

    In the corridor, the cell next to the goal still backs up
    to 1 at gamma 0, because one step lands on the reward. Two
    steps away, no single action lands on the goal, so every
    action backs up to 0 times anything, which is 0. All four
    actions tie, the tie goes to the lowest index, up, and up
    in a one-row grid is a wall, so the greedy policy stays in
    place. Over 20 moves it never leaves the start cell, while
    the same corridor at gamma 0.9 reaches the goal in 3 moves.
    The failure is the discount, not the grid: one number set
    to its extreme quietly cuts the planner's horizon to a
    single step.
    """
    rewards, terminals = corridor()
    values, policy, _ = value_iteration(rewards, terminals, gamma=0.0)
    assert np.allclose(values, [[0.0, 0.0, 1.0, 0.0]], atol=1e-12)
    path = follow_policy((0, 0), policy, terminals, max_steps=20)
    assert path == [(0, 0)] * 21

    values9, policy9, _ = value_iteration(rewards, terminals, gamma=0.9)
    path9 = follow_policy((0, 0), policy9, terminals, max_steps=20)
    assert path9 == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_terminal_and_wall_rules():
    """Terminals stay at 0 with no action, and walls hold position."""
    rewards, terminals = demo_grid()
    values, policy, _ = value_iteration(rewards, terminals, gamma=0.9)
    assert float(values[3, 3]) == 0.0
    assert float(values[3, 2]) == 0.0
    assert int(policy[3, 3]) == -1
    assert int(policy[3, 2]) == -1
    # The cell left of the pit points up, away from the -1 entry.
    assert int(policy[3, 1]) == 0
    # A rollout that starts on a terminal stops at once.
    assert follow_policy((3, 3), policy, terminals) == [(3, 3)]


def test_reproducible_and_validated():
    """The solver is deterministic, and bad inputs are refused."""
    rewards, terminals = demo_grid()
    first = value_iteration(rewards, terminals, gamma=0.9)
    second = value_iteration(rewards, terminals, gamma=0.9)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[2] == second[2]

    for bad in (
        lambda: value_iteration(rewards, terminals, gamma=-0.1),
        lambda: value_iteration(rewards, terminals, gamma=1.5),
        lambda: value_iteration(rewards, terminals, tol=0.0),
        lambda: value_iteration(rewards, terminals, max_iter=0),
        lambda: value_iteration([1.0, 2.0], [[False, False]]),
        lambda: value_iteration(rewards, terminals[:2]),
        lambda: value_iteration([[float("nan")]], [[False]]),
        lambda: follow_policy((9, 9), first[1], terminals),
        lambda: follow_policy((0, 0), first[1], terminals, max_steps=-1),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
