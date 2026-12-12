"""Tests for policy-iteration: it evaluates a fixed policy
exactly and improves it to the hand-checkable optimum of a
small corridor and a grid with a pit, but planned on a model
that leaves the pit out, the policy it certifies as optimal
walks straight into that pit on the real grid.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_policy_iteration",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
evaluate_policy = _impl.evaluate_policy
policy_iteration = _impl.policy_iteration
follow_policy = _impl.follow_policy
corridor = _impl.corridor
demo_grid = _impl.demo_grid
planner_grid = _impl.planner_grid


def test_works():
    """Policy iteration matches the hand-computed corridor values."""
    rewards, terminals = corridor()
    values, policy, rounds = policy_iteration(rewards, terminals, gamma=0.9)

    # Entering the goal pays 1, so the cell next to it is worth
    # 1, the next one back 0.9, and the far end 0.9 squared.
    assert np.allclose(values, [[0.81, 0.9, 1.0, 0.0]], atol=1e-8)
    # Right is action 3, and it is optimal in every live cell.
    assert policy.tolist() == [[3, 3, 3, -1]]
    assert 1 <= rounds <= 5

    # Exact evaluation of that optimal policy returns its values,
    # and exact evaluation of the all-up starting policy, which
    # never moves in a one-row corridor, returns all zeros.
    assert np.allclose(
        evaluate_policy(rewards, terminals, policy, gamma=0.9),
        [[0.81, 0.9, 1.0, 0.0]],
        atol=1e-8,
    )
    stuck = np.array([[0, 0, 0, -1]])
    assert np.allclose(
        evaluate_policy(rewards, terminals, stuck, gamma=0.9),
        [[0.0, 0.0, 0.0, 0.0]],
        atol=1e-12,
    )

    # On the demo grid the improved policy reaches the goal in
    # the Manhattan distance of 6 moves and never enters the pit,
    # with the same optimal values value iteration finds.
    rewards, terminals = demo_grid()
    values, policy, rounds = policy_iteration(rewards, terminals, gamma=0.9)
    path = follow_policy((0, 0), policy, terminals)
    assert path[-1] == (3, 3)
    assert len(path) - 1 == 6
    assert (3, 2) not in path
    assert abs(float(values[2, 3]) - 1.0) < 1e-8
    assert abs(float(values[0, 0]) - 0.9 ** 5) < 1e-8
    assert 1 <= rounds <= 10


def test_breaks():
    """A model that leaves out the pit certifies a path into it.

    The planner grid is the demo grid with one reward missing:
    the pit cell pays 0 and ends nothing. Policy iteration does
    its job perfectly on that model and certifies a shortest
    path that runs down the left column and along the bottom
    row, passing through the pit cell on its way to the goal.
    Followed on the real grid, where that cell is a terminal
    pit paying -1, the same policy ends the episode there, one
    cell short of the goal, collecting -1 instead of 1. The
    failure is not in the solver: judged against the model it
    was given, the policy really is optimal. A reward the
    model forgets is a reward the policy never learns to fear.
    """
    plan_rewards, plan_terminals = planner_grid()
    _, plan_policy, _ = policy_iteration(
        plan_rewards, plan_terminals, gamma=0.9
    )
    planned_path = follow_policy((0, 0), plan_policy, plan_terminals)
    assert planned_path[-1] == (3, 3)
    assert (3, 2) in planned_path

    rewards, terminals = demo_grid()
    real_path = follow_policy((0, 0), plan_policy, terminals)
    assert real_path[-1] == (3, 2)
    assert (3, 3) not in real_path
    assert float(rewards[real_path[-1]]) == -1.0

    # Planned on the true model, the same solver keeps its
    # distance and reaches the goal instead.
    _, true_policy, _ = policy_iteration(rewards, terminals, gamma=0.9)
    true_path = follow_policy((0, 0), true_policy, terminals)
    assert true_path[-1] == (3, 3)
    assert (3, 2) not in true_path


def test_terminal_and_wall_rules():
    """Terminals stay at 0 with no action, and walls hold position."""
    rewards, terminals = demo_grid()
    values, policy, _ = policy_iteration(rewards, terminals, gamma=0.9)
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
    first = policy_iteration(rewards, terminals, gamma=0.9)
    second = policy_iteration(rewards, terminals, gamma=0.9)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[2] == second[2]

    for bad in (
        lambda: policy_iteration(rewards, terminals, gamma=-0.1),
        lambda: policy_iteration(rewards, terminals, gamma=1.5),
        lambda: policy_iteration(rewards, terminals, max_iter=0),
        lambda: policy_iteration([1.0, 2.0], [[False, False]]),
        lambda: policy_iteration(rewards, terminals[:2]),
        lambda: policy_iteration([[float("nan")]], [[False]]),
        lambda: evaluate_policy(rewards, terminals, first[1], tol=0.0),
        lambda: evaluate_policy(rewards, terminals, first[1][:, :2]),
        lambda: evaluate_policy(
            rewards, terminals, np.full(rewards.shape, 7)
        ),
        lambda: follow_policy((9, 9), first[1], terminals),
        lambda: follow_policy((0, 0), first[1], terminals, max_steps=-1),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
