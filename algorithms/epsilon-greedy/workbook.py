"""Epsilon-greedy workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


class EpsilonGreedy:
    """TODO: epsilon-greedy with a running mean reward per arm."""

    def __init__(self, n_arms, epsilon=0.1, seed=0):
        if int(n_arms) <= 0:
            raise ValueError("n_arms must be positive")
        if not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon must lie between 0 and 1")
        self.n_arms = int(n_arms)
        self.epsilon = float(epsilon)
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.means = np.zeros(self.n_arms, dtype=float)
        self.total = 0
        self.rng = np.random.default_rng(seed)

    def select_arm(self):
        """TODO: return the first arm with a count of 0, if any.
        Otherwise draw self.rng.random(): below epsilon return a
        uniform random arm from self.rng.integers(n_arms), and
        otherwise return the argmax of means as an int."""
        raise NotImplementedError("TODO: implement select_arm")

    def update(self, arm, reward):
        """TODO: check arm is in range and reward is finite, then
        add 1 to counts[arm] and total, and move means[arm]
        toward reward by (reward - means[arm]) / counts[arm]."""
        raise NotImplementedError("TODO: implement update")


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
    holder = {}

    def _updates():
        learner = EpsilonGreedy(2, epsilon=0.0, seed=0)
        for reward in (1.0, 0.0, 1.0):
            learner.update(0, reward)
        learner.update(1, 0.0)
        holder["learner"] = learner

    def _means():
        if "learner" not in holder:
            raise NotImplementedError("TODO: implement update first")
        learner = holder["learner"]
        if learner.counts.tolist() != [3, 1]:
            raise AssertionError("counts should be [3, 1]")
        if abs(float(learner.means[0]) - 2.0 / 3.0) > 1e-12:
            raise AssertionError("mean of arm 0 is not 2/3")

    def _select():
        if "learner" not in holder:
            raise NotImplementedError("TODO: implement update first")
        fresh = EpsilonGreedy(3, epsilon=0.0, seed=0)
        if fresh.select_arm() != 0:
            raise AssertionError("an unpulled arm should be selected first")
        fresh.update(0, 0.0)
        if fresh.select_arm() != 1:
            raise AssertionError("the next unpulled arm should be selected")
        greedy = EpsilonGreedy(2, epsilon=0.0, seed=0)
        greedy.update(0, 0.0)
        greedy.update(1, 1.0)
        if greedy.select_arm() != 1:
            raise AssertionError("pure greed should pick the best mean")

    results = [
        _check("update", _updates),
        _check("running means and counts match the hand count", _means),
        _check("select_arm tries new arms first, then takes the best mean", _select),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_epsilon-greedy.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
