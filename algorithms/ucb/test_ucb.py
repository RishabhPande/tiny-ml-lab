"""Tests for UCB1: on arms paying 0 or 1 it finds the best arm
and pulls it most steps, but one reward far outside the 0 to 1
range the bonus formula assumes leaves a mean so large that
the learner wastes dozens of pulls diluting it.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_ucb",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
UCB1 = _impl.UCB1
run_bandit = _impl.run_bandit


def test_works():
    """UCB1 settles on the best of three fixed Bernoulli arms."""
    probs = np.array([0.2, 0.5, 0.8])
    pulls, rewards = run_bandit(probs, 2000, seed=0)
    counts = np.bincount(pulls, minlength=3)

    # Most pulls go to the best arm. The worse arms keep a small
    # logarithmic dribble, because their bonuses regrow while
    # they sit unpulled, but it stays a dribble.
    assert counts[2] > 1700
    assert counts[0] < 100
    assert counts[1] < 200
    # The payoff beats the 0.5 average of pulling uniformly.
    assert float(np.mean(rewards)) > 0.7

    # A learner run by hand on the same arms ends with running
    # means in the true order and the best mean near 0.8.
    learner = UCB1(3)
    env = np.random.default_rng(999)
    for _ in range(2000):
        arm = learner.select_arm()
        learner.update(arm, 1.0 if env.random() < probs[arm] else 0.0)
    assert float(learner.means[2]) > float(learner.means[1]) > float(learner.means[0])
    assert abs(float(learner.means[2]) - 0.8) < 0.05


def test_breaks():
    """One freak reward of 50 hijacks the learner for dozens of pulls.

    The bonus sqrt(2 ln t / n) is a confidence width for rewards
    between 0 and 1. Arm 1 pays a single freak 50, a logging
    glitch, then pays 0 on every pull after that. Arm 0 pays 1
    nine times out of ten in a fixed cycle. Nothing in the
    learner checks the range, so arm 1's mean starts at 50 and
    the only way back is dilution, one zero at a time: 50, 25,
    16.7, and so on. Over the next 100 steps the learner wastes
    more than 40 pulls on an arm that has paid nothing since
    the glitch. The control run, where the first reward of arm
    1 is an in-range 1 instead, drops the arm after a handful
    of pulls, which shows the damage is done by the single
    out-of-range number, not by the arm itself.
    """
    def run(first_reward_arm1):
        learner = UCB1(2)
        learner.update(0, 1.0)
        learner.update(1, first_reward_arm1)
        cycle = [1.0] * 9 + [0.0]
        used = 0
        wasted = 0
        for _ in range(100):
            arm = learner.select_arm()
            if arm == 0:
                reward = cycle[used % len(cycle)]
                used += 1
            else:
                reward = 0.0
                wasted += 1
            learner.update(arm, reward)
        return wasted

    wasted = run(50.0)
    assert wasted >= 40
    # In range, the same arm paying 0 is dropped almost at once.
    assert run(1.0) <= 15


def test_means_and_bounds():
    """Running means, counts and bonuses follow the formulas exactly."""
    learner = UCB1(2)
    for reward in (1.0, 0.0, 1.0):
        learner.update(0, reward)
    learner.update(1, 0.0)

    assert learner.counts.tolist() == [3, 1]
    assert learner.total == 4
    assert abs(float(learner.means[0]) - 2.0 / 3.0) < 1e-12
    assert float(learner.means[1]) == 0.0
    bounds = learner.upper_bounds()
    bonus0 = np.sqrt(2.0 * np.log(4) / 3.0)
    bonus1 = np.sqrt(2.0 * np.log(4) / 1.0)
    assert abs(float(bounds[0]) - (2.0 / 3.0 + bonus0)) < 1e-12
    assert abs(float(bounds[1]) - bonus1) < 1e-12
    # An arm never pulled has an infinite bound, so it goes first.
    fresh = UCB1(3)
    assert fresh.select_arm() == 0
    fresh.update(0, 0.0)
    assert fresh.select_arm() == 1


def test_reproducible_and_validated():
    """The learner is deterministic; bad inputs are refused."""
    first = UCB1(3)
    second = UCB1(3)
    env_first = np.random.default_rng(5)
    env_second = np.random.default_rng(5)
    seq_first, seq_second = [], []
    for _ in range(50):
        arm = first.select_arm()
        first.update(arm, 1.0 if env_first.random() < 0.5 else 0.0)
        seq_first.append(arm)
        arm = second.select_arm()
        second.update(arm, 1.0 if env_second.random() < 0.5 else 0.0)
        seq_second.append(arm)
    assert seq_first == seq_second

    for bad in (
        lambda: UCB1(0),
        lambda: UCB1(2, exploration=0.0),
        lambda: UCB1(2).update(2, 1.0),
        lambda: UCB1(2).update(0, float("nan")),
        lambda: UCB1(2).update(0, float("inf")),
        lambda: run_bandit([0.5, 1.5], 10),
        lambda: run_bandit([0.5], 0),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
