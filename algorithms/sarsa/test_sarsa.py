"""Tests for sarsa: epsilon-greedy SARSA learns action values
close to the hand count on a corridor and a greedy policy that
reaches the goal of the demo grid without the pit, but with
epsilon set to zero it never explores, walks up to the top
row from wherever it starts, and learns exactly nothing.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_sarsa",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
sarsa = _impl.sarsa
greedy_policy = _impl.greedy_policy
follow_policy = _impl.follow_policy
corridor = _impl.corridor
demo_grid = _impl.demo_grid


def test_works():
    """SARSA matches the hand-computed corridor values closely."""
    rewards, terminals = corridor()
    q_values, policy = sarsa(rewards, terminals, gamma=0.9)

    # Moving right is optimal everywhere: the values should sit
    # near the hand count 0.81, 0.9, 1 for the three live cells.
    right = q_values[0, :, 3]
    assert np.allclose(right[:3], [0.81, 0.9, 1.0], atol=0.15)
    assert policy.tolist() == [[3, 3, 3, -1]]

    # On the demo grid the greedy policy reaches the goal in the
    # Manhattan distance of 6 moves and never enters the pit, and
    # the cell above the goal has learned that stepping down pays 1.
    rewards, terminals = demo_grid()
    q_values, policy = sarsa(rewards, terminals, gamma=0.9)
    path = follow_policy((0, 0), policy, terminals)
    assert path[-1] == (3, 3)
    assert len(path) - 1 == 6
    assert (3, 2) not in path
    assert abs(float(q_values[2, 3, 1]) - 1.0) < 0.15
    assert abs(float(np.max(q_values[0, 0])) - 0.9 ** 5) < 0.2


def test_breaks():
    """Zero exploration means zero learning, however long it runs.

    With epsilon 0 the agent always takes the argmax of its
    values. Every value starts at 0, ties go to the first
    action, up, so from wherever an episode starts the agent
    walks up to the top row and bumps the wall there. No
    episode ever reaches a terminal cell, so the SARSA update
    only ever grades pairs against other zero pairs, and
    nothing ever changes: after hundreds of episodes every
    value is still exactly 0 and the greedy policy points up
    in every cell, so following it from the corner never
    moves at all. The same learner with epsilon
    0.1 on the same grid reaches the goal, so the failure is
    the missing exploration, not the update rule. An on-policy
    learner cannot grade an action it never takes.
    """
    rewards, terminals = demo_grid()
    q_values, policy = sarsa(
        rewards, terminals, gamma=0.9, epsilon=0.0, episodes=300,
    )
    assert np.all(q_values == 0.0)
    assert np.all(policy[~terminals] == 0)
    path = follow_policy((0, 0), policy, terminals, max_steps=10)
    assert len(path) == 11
    assert all(state == (0, 0) for state in path)

    _, learned = sarsa(rewards, terminals, gamma=0.9)
    assert follow_policy((0, 0), learned, terminals)[-1] == (3, 3)


def test_terminal_and_wall_rules():
    """Terminals stay at 0 with no action, and walls hold position."""
    rewards, terminals = demo_grid()
    q_values, policy = sarsa(rewards, terminals, gamma=0.9)
    assert np.all(q_values[3, 3] == 0.0)
    assert np.all(q_values[3, 2] == 0.0)
    assert int(policy[3, 3]) == -1
    assert int(policy[3, 2]) == -1
    # A rollout that starts on a terminal stops at once.
    assert follow_policy((3, 3), policy, terminals) == [(3, 3)]


def test_reproducible_and_validated():
    """Same seed, same values, and bad inputs are refused."""
    rewards, terminals = demo_grid()
    first = sarsa(rewards, terminals, episodes=200)
    second = sarsa(rewards, terminals, episodes=200)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])

    for bad in (
        lambda: sarsa(rewards, terminals, gamma=-0.1),
        lambda: sarsa(rewards, terminals, gamma=1.5),
        lambda: sarsa(rewards, terminals, alpha=0.0),
        lambda: sarsa(rewards, terminals, alpha=1.5),
        lambda: sarsa(rewards, terminals, epsilon=-0.1),
        lambda: sarsa(rewards, terminals, epsilon=1.5),
        lambda: sarsa(rewards, terminals, episodes=0),
        lambda: sarsa(rewards, terminals, max_steps=0),
        lambda: sarsa(np.zeros((2, 2)), np.ones((2, 2), dtype=bool)),
        lambda: sarsa([1.0, 2.0], [[False, False]]),
        lambda: sarsa(rewards, terminals[:2]),
        lambda: sarsa([[float("nan")]], [[False]]),
        lambda: greedy_policy(first[0][:, :, :2], terminals),
        lambda: follow_policy((9, 9), first[1], terminals),
        lambda: follow_policy((0, 0), first[1], terminals, max_steps=-1),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
