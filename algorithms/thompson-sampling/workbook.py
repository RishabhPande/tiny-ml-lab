"""Thompson sampling workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


class ThompsonSampling:
    """TODO: Thompson sampling with a Beta posterior on every arm."""

    def __init__(self, n_arms, seed=0):
        if int(n_arms) <= 0:
            raise ValueError("n_arms must be positive")
        self.n_arms = int(n_arms)
        self.alpha = np.ones(self.n_arms, dtype=float)
        self.beta = np.ones(self.n_arms, dtype=float)
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.rng = np.random.default_rng(seed)

    def select_arm(self):
        """TODO: draw one sample from each arm's Beta(alpha, beta)
        posterior with self.rng.beta and return the argmax as an
        int."""
        raise NotImplementedError("TODO: implement select_arm")

    def update(self, arm, reward):
        """TODO: check arm is in range and reward is 0 or 1, then
        add 1 to alpha[arm] on a reward of 1 or to beta[arm] on
        a reward of 0, and add 1 to counts[arm]."""
        raise NotImplementedError("TODO: implement update")

    def estimated_means(self):
        """TODO: return alpha divided by (alpha + beta)."""
        raise NotImplementedError("TODO: implement estimated_means")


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
        learner = ThompsonSampling(2, seed=0)
        for _ in range(3):
            learner.update(0, 1)
        learner.update(0, 0)
        holder["learner"] = learner

    def _means():
        if "learner" not in holder:
            raise NotImplementedError("TODO: implement update first")
        means = holder["learner"].estimated_means()
        if abs(float(means[0]) - 4.0 / 6.0) > 1e-12:
            raise AssertionError("posterior mean of arm 0 is not 4/6")
        if abs(float(means[1]) - 0.5) > 1e-12:
            raise AssertionError("an untouched arm should keep mean 0.5")

    def _select():
        learner = ThompsonSampling(3, seed=7)
        twin = ThompsonSampling(3, seed=7)
        seq = [learner.select_arm() for _ in range(25)]
        if seq != [twin.select_arm() for _ in range(25)]:
            raise AssertionError("same seed should give the same choices")
        if not all(0 <= arm < 3 for arm in seq):
            raise AssertionError("select_arm returned an arm out of range")

    results = [
        _check("update", _updates),
        _check("estimated_means matches the hand count", _means),
        _check("select_arm is in range and reproducible", _select),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_thompson_sampling.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
