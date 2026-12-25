"""Tests for monte-carlo: first-visit Monte Carlo prediction
matches the hand count exactly on a corridor and on the demo
grid, but a policy whose episodes never end gives it no
return to average, so it learns exactly nothing.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_monte_carlo",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
monte_carlo = _impl.monte_carlo
corridor = _impl.corridor
demo_grid = _impl.demo_grid


def test_works():
    """Monte Carlo matches the hand-computed values closely."""
    rewards, terminals, policy = corridor()
    values = monte_carlo(rewards, terminals, policy, gamma=0.9)

    # The moves are deterministic, so every return after a
    # cell is the same number and the averages are the hand
    # count itself: 0.81, 0.9, 1 for the three live cells.
    assert np.allclose(values[0], [0.81, 0.9, 1.0, 0.0], atol=0.01)

    # On the demo grid the policy reaches the goal from
    # everywhere: the corner is 6 moves away, so its value is
    # 0.9 to the 5th, and the cell above the goal is worth 1.
    rewards, terminals, policy = demo_grid()
    values = monte_carlo(rewards, terminals, policy, gamma=0.9)
    assert abs(float(values[0, 0]) - 0.9 ** 5) < 0.01
    assert abs(float(values[2, 3]) - 1.0) < 0.01
    assert abs(float(values[0, 3]) - 0.9 ** 2) < 0.01
    assert abs(float(values[3, 0]) - 0.9 ** 4) < 0.01


def test_breaks():
    """A policy that never ends an episode teaches nothing.

    Point the policy up in every live cell and the agent walks
    to the top row and bumps the wall there. No episode ever
    reaches a terminal cell, so every episode is cut off
    when it repeats or hits the step limit, because a partial
    episode has no return to average. After hundreds of
    episodes every value is still exactly 0. The same method
    on the same grid under a policy that does finish reaches
    the hand count, so the failure is the unfinished episodes,
    not the averaging. A method that learns from complete
    episodes alone can learn nothing from one that never
    completes.
    """
    rewards, terminals, _ = demo_grid()
    stuck = np.full((4, 4), 0, dtype=int)
    stuck[terminals] = -1
    values = monte_carlo(rewards, terminals, stuck, gamma=0.9,
                         episodes=300)
    assert np.all(values == 0.0)

    _, _, policy = demo_grid()
    learned = monte_carlo(rewards, terminals, policy, gamma=0.9)
    assert abs(float(learned[0, 0]) - 0.9 ** 5) < 0.01


def test_terminals_and_short_episodes():
    """Terminals stay at 0, and a step limit can starve learning."""
    rewards, terminals, policy = demo_grid()
    values = monte_carlo(rewards, terminals, policy, gamma=0.9)
    assert float(values[3, 3]) == 0.0
    assert float(values[3, 2]) == 0.0

    # The corridor needs 3 moves from its far end. A step
    # limit of 1 cuts off every episode that starts more than
    # one move from the goal, so those cells learn nothing at
    # that limit, while the cell next to the goal, the only
    # one whose episodes can finish in a single move, does.
    rewards, terminals, policy = corridor()
    starved = monte_carlo(rewards, terminals, policy, gamma=0.9,
                          episodes=300, max_steps=1)
    assert float(starved[0, 0]) == 0.0
    assert float(starved[0, 1]) == 0.0
    assert abs(float(starved[0, 2]) - 1.0) < 0.01


def test_reproducible_and_validated():
    """Same seed, same values, and bad inputs are refused."""
    rewards, terminals, policy = demo_grid()
    first = monte_carlo(rewards, terminals, policy, episodes=200)
    second = monte_carlo(rewards, terminals, policy, episodes=200)
    assert np.array_equal(first, second)

    bad_policy = policy.copy()
    bad_policy[0, 0] = -1
    wild_policy = policy.copy()
    wild_policy[0, 0] = 4
    for bad in (
        lambda: monte_carlo(rewards, terminals, policy, gamma=-0.1),
        lambda: monte_carlo(rewards, terminals, policy, gamma=1.5),
        lambda: monte_carlo(rewards, terminals, policy, episodes=0),
        lambda: monte_carlo(rewards, terminals, policy, max_steps=0),
        lambda: monte_carlo(rewards, terminals, bad_policy),
        lambda: monte_carlo(rewards, terminals, wild_policy),
        lambda: monte_carlo(rewards, terminals, policy[:2]),
        lambda: monte_carlo(rewards, terminals[:2], policy),
        lambda: monte_carlo([1.0, 2.0], [[False, False]],
                            [[3, 3]]),
        lambda: monte_carlo([[float("nan")]], [[False]], [[3]]),
        lambda: monte_carlo(np.zeros((2, 2)),
                            np.ones((2, 2), dtype=bool),
                            np.full((2, 2), -1)),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_repeated_state_ends_deterministic_episode_early(monkeypatch):
    rewards = np.array([[3.0, 5.0, 9.0]])
    terminals = np.array([[False, False, True]])
    policy = np.array([[3, 2, -1]])  # The two live states send each other back.
    raw_next_state = _impl.next_state
    transitions = 0

    def count_step(*args):
        nonlocal transitions
        transitions += 1
        return raw_next_state(*args)

    monkeypatch.setattr(_impl, 'next_state', count_step)
    result = monte_carlo(rewards, terminals, policy, episodes=12, max_steps=500)
    np.testing.assert_array_equal(result, np.zeros_like(rewards))
    assert transitions == 24
