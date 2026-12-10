"""Tests for epsilon-greedy: with epsilon at 0.1 it finds the
best arm and pulls it most steps, but with epsilon at 0 it
never explores, so one lucky first pull on a bad arm locks it
away from a better arm forever.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_epsilon_greedy",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
EpsilonGreedy = _impl.EpsilonGreedy
run_bandit = _impl.run_bandit


def test_works():
    """Epsilon-greedy settles on the best of three Bernoulli arms."""
    probs = np.array([0.2, 0.5, 0.8])
    pulls, rewards = run_bandit(probs, 2000, seed=0, epsilon=0.1)
    counts = np.bincount(pulls, minlength=3)

    # Most pulls go to the best arm. The fixed epsilon keeps a
    # random trickle running on the other arms forever, roughly
    # one pull in ten split between them, but it stays a trickle.
    assert counts[2] > 1400
    assert counts[0] < 300
    assert counts[1] < 300
    # The payoff beats the 0.5 average of pulling uniformly.
    assert float(np.mean(rewards)) > 0.65

    # A learner run by hand on the same arms ends with running
    # means in the true order and the best mean near 0.8.
    learner = EpsilonGreedy(3, epsilon=0.1, seed=0)
    env = np.random.default_rng(999)
    for _ in range(2000):
        arm = learner.select_arm()
        learner.update(arm, 1.0 if env.random() < probs[arm] else 0.0)
    assert float(learner.means[2]) > float(learner.means[1]) > float(learner.means[0])
    assert abs(float(learner.means[2]) - 0.8) < 0.05


def test_breaks():
    """Zero exploration locks the learner onto the first lucky arm.

    Arm 0 pays 1 on its first pull, a fluke, then pays 0 on
    every pull after that. Arm 1 pays 0 on its first pull, bad
    luck, then pays 1 nine times out of ten in a fixed cycle.
    With epsilon at 0 the learner never explores: it compares
    a mean of 1 built on the fluke against a mean of 0 built on
    the bad luck, picks arm 0, gets 0, and watches that mean
    fall as 1, 1/2, 1/3, and so on. That mean stays above 0
    forever, so arm 1 never wins the argmax and never gets the
    pull that would correct the record. Over the next 100 steps
    the good arm is pulled zero times. The control run, the
    same setup with epsilon at 0.1, explores its way onto arm
    1 within those 100 steps and ends up pulling it often,
    which shows the lock-in is caused by the missing
    exploration, not by the arms.
    """
    def run(epsilon, n_steps):
        learner = EpsilonGreedy(2, epsilon=epsilon, seed=0)
        learner.update(0, 1.0)
        learner.update(1, 0.0)
        cycle = [1.0] * 9 + [0.0]
        used = 0
        good_pulls = 0
        for _ in range(n_steps):
            arm = learner.select_arm()
            if arm == 1:
                reward = cycle[used % len(cycle)]
                used += 1
                good_pulls += 1
            else:
                reward = 0.0
            learner.update(arm, reward)
        return learner, good_pulls

    learner, good_pulls = run(0.0, 100)
    assert good_pulls == 0
    assert learner.counts.tolist() == [101, 1]
    assert abs(float(learner.means[0]) - 1.0 / 101.0) < 1e-12
    assert float(learner.means[1]) == 0.0

    # With one-in-ten exploration the same trap is escaped fast,
    # and over a longer run the good arm takes most pulls.
    _, good_pulls_ten = run(0.1, 100)
    assert good_pulls_ten >= 3
    learner_ten, good_pulls_long = run(0.1, 1000)
    assert good_pulls_long > 700
    assert float(learner_ten.means[1]) > 0.0


def test_means_and_counts():
    """Running means and counts follow the update rule exactly."""
    learner = EpsilonGreedy(2, epsilon=0.1, seed=0)
    for reward in (1.0, 0.0, 1.0):
        learner.update(0, reward)
    learner.update(1, 0.0)

    assert learner.counts.tolist() == [3, 1]
    assert learner.total == 4
    assert abs(float(learner.means[0]) - 2.0 / 3.0) < 1e-12
    assert float(learner.means[1]) == 0.0

    # An arm never pulled is selected before any coin flip, in
    # index order, whatever epsilon is.
    fresh = EpsilonGreedy(3, epsilon=0.0, seed=0)
    assert fresh.select_arm() == 0
    fresh.update(0, 0.0)
    assert fresh.select_arm() == 1
    # Pure greed then sticks with the best mean it has seen.
    greedy = EpsilonGreedy(2, epsilon=0.0, seed=0)
    greedy.update(0, 0.0)
    greedy.update(1, 1.0)
    assert greedy.select_arm() == 1


def test_reproducible_and_validated():
    """Same seed, same run; bad inputs are refused."""
    pulls_first, rewards_first = run_bandit([0.2, 0.5, 0.8], 500, seed=3)
    pulls_second, rewards_second = run_bandit([0.2, 0.5, 0.8], 500, seed=3)
    assert pulls_first.tolist() == pulls_second.tolist()
    assert rewards_first.tolist() == rewards_second.tolist()

    for bad in (
        lambda: EpsilonGreedy(0),
        lambda: EpsilonGreedy(2, epsilon=-0.1),
        lambda: EpsilonGreedy(2, epsilon=1.5),
        lambda: EpsilonGreedy(2).update(2, 1.0),
        lambda: EpsilonGreedy(2).update(0, float("nan")),
        lambda: EpsilonGreedy(2).update(0, float("inf")),
        lambda: run_bandit([0.5, 1.5], 10),
        lambda: run_bandit([0.5], 0),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
