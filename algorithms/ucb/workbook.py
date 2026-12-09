"""UCB workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


class UCB1:
    """TODO: UCB1 with a running mean and a confidence bonus per arm."""

    def __init__(self, n_arms, exploration=2.0):
        if int(n_arms) <= 0:
            raise ValueError("n_arms must be positive")
        if float(exploration) <= 0.0:
            raise ValueError("exploration must be positive")
        self.n_arms = int(n_arms)
        self.exploration = float(exploration)
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.means = np.zeros(self.n_arms, dtype=float)
        self.total = 0

    def upper_bounds(self):
        """TODO: return an array that is inf for arms never pulled
        and mean + sqrt(exploration * log(max(total, 1)) / counts)
        for the rest."""
        raise NotImplementedError("TODO: implement upper_bounds")

    def select_arm(self):
        """TODO: return the argmax of upper_bounds() as an int."""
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
        learner = UCB1(2)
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

    def _bounds():
        if "learner" not in holder:
            raise NotImplementedError("TODO: implement update first")
        bounds = holder["learner"].upper_bounds()
        want = 2.0 / 3.0 + np.sqrt(2.0 * np.log(4) / 3.0)
        if abs(float(bounds[0]) - want) > 1e-12:
            raise AssertionError("upper bound of arm 0 does not match the formula")
        fresh = UCB1(3)
        if fresh.select_arm() != 0:
            raise AssertionError("an unpulled arm should be selected first")

    results = [
        _check("update", _updates),
        _check("running means and counts match the hand count", _means),
        _check("upper_bounds matches the formula", _bounds),
    ]
    if all(results):
        print("All parts implemented. Now run: pytest test_ucb.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
