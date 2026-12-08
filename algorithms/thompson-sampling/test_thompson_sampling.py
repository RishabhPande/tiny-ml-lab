"""Tests for Thompson sampling: on fixed arms it finds the best
arm and pulls it almost every step, but after a few thousand
confident pulls a swapped pair of arms goes unnoticed, because
the arm it believes is bad is never sampled again.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_thompson_sampling",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
ThompsonSampling = _impl.ThompsonSampling
run_bandit = _impl.run_bandit


def test_works():
    """Thompson sampling settles on the best of three fixed arms."""
    probs = np.array([0.2, 0.5, 0.8])
    pulls, rewards = run_bandit(probs, 2000, seed=0)
    counts = np.bincount(pulls, minlength=3)

    # Almost every pull goes to the best arm, and the two worse
    # arms are only sampled a handful of times each.
    assert counts[2] > 1800
    assert counts[0] < 100
    assert counts[1] < 100
    # The payoff beats the 0.5 average of pulling uniformly.
    assert float(np.mean(rewards)) > 0.7

    # A learner run by hand on the same arms ends with its
    # posterior mean for the best arm next to the true 0.8.
    learner = ThompsonSampling(3, seed=0)
    env = np.random.default_rng(999)
    for _ in range(2000):
        arm = learner.select_arm()
        learner.update(arm, 1.0 if env.random() < probs[arm] else 0.0)
    means = learner.estimated_means()
    assert abs(float(means[2]) - 0.8) < 0.05
    assert float(means[2]) > float(means[1]) > float(means[0])


def test_breaks():
    """A confident posterior cannot notice that the arms swapped.

    Two arms pay 0.9 and 0.1 for 3000 steps, so the learner pulls
    the good arm almost every time and its posterior sharpens to
    a mean near 0.9 against near 0.17. The probabilities then
    swap in secret. Over the next 300 steps the new best arm is
    pulled at most a couple of times: its posterior sample has
    to beat a near-certain draw from thousands of old wins, so
    it essentially never wins, it is never pulled, and no reward
    from it can ever correct the belief. The estimated means
    still rank the now-worse arm first long after the swap.
    """
    learner = ThompsonSampling(2, seed=0)
    env = np.random.default_rng(999)
    fixed = np.array([0.9, 0.1])
    for _ in range(3000):
        arm = learner.select_arm()
        learner.update(arm, 1.0 if env.random() < fixed[arm] else 0.0)
    assert learner.counts[0] > 2900
    assert float(learner.estimated_means()[0]) > 0.85

    swapped = fixed[::-1]
    new_best_pulls = 0
    for _ in range(300):
        arm = learner.select_arm()
        learner.update(arm, 1.0 if env.random() < swapped[arm] else 0.0)
        if arm == int(np.argmax(swapped)):
            new_best_pulls += 1
    # The new best arm is effectively never tried again.
    assert new_best_pulls <= 2
    # And the ranking is still the old, wrong one.
    means = learner.estimated_means()
    assert float(means[0]) > float(means[1])


def test_posterior_updates():
    """Rewards move alpha, misses move beta, means follow exactly."""
    learner = ThompsonSampling(2, seed=0)
    for _ in range(3):
        learner.update(0, 1)
    learner.update(0, 0)
    learner.update(1, 0)

    assert learner.alpha.tolist() == [4.0, 1.0]
    assert learner.beta.tolist() == [2.0, 2.0]
    assert learner.counts.tolist() == [4, 1]
    means = learner.estimated_means()
    assert float(means[0]) == 4.0 / 6.0
    assert float(means[1]) == 1.0 / 3.0


def test_reproducible_and_validated():
    """Same seed, same choices; bad inputs are refused."""
    first = ThompsonSampling(3, seed=7)
    second = ThompsonSampling(3, seed=7)
    seq_first = [first.select_arm() for _ in range(25)]
    seq_second = [second.select_arm() for _ in range(25)]
    assert seq_first == seq_second
    assert all(0 <= arm < 3 for arm in seq_first)

    for bad in (
        lambda: ThompsonSampling(0),
        lambda: ThompsonSampling(2).update(2, 1),
        lambda: ThompsonSampling(2).update(0, 0.5),
        lambda: run_bandit([0.5, 1.5], 10),
        lambda: run_bandit([0.5], 0),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
