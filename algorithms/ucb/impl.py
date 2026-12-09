"""UCB: learn the best arm by trusting a mean plus a bonus

A multi-armed bandit is the simplest explore-or-exploit problem:
several arms pay a reward with unknown probabilities, and each
step you must pick one arm to pull. UCB1 (Upper Confidence
Bound) keeps the running mean reward of every arm and adds an
exploration bonus that shrinks as an arm is pulled and grows
slowly with the total number of steps: bonus = sqrt(2 * ln(t) /
n_arm), where t is the step count and n_arm is how often that
arm has been tried. It pulls the arm with the highest mean plus
bonus, so an arm nobody has tried in a while becomes attractive
again on schedule, not by luck. Every arm is tried once first.
On a fixed set of arms paying 0 or 1 it settles on the best
one, with a tidy logarithmic dribble of pulls on the rest. The
bonus formula quietly assumes every reward lies between 0 and
1, and nothing here checks that. One freak reward of 50 on a
bad arm, a logging glitch or a one-off jackpot, puts its mean
at 50, and the only way back is dilution: the learner keeps
pulling that arm while the mean crawls down as 50, 25, 16.7
and so on, wasting dozens of pulls on an arm that has paid
nothing since, while a good arm sits idle (numpy only).
Run: python algorithms/ucb/impl.py
"""

import numpy as np


def run_bandit(probs, n_steps, seed=0, exploration=2.0):
    """Run UCB1 against Bernoulli arms.

    probs holds the true reward probability of each arm. Returns
    (pulls, rewards): the arm chosen and the reward received at
    each of the n_steps steps. The environment draws use a
    generator seeded from seed, so the same seed reproduces the
    whole run. The learner itself is deterministic.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("probs must be a non-empty 1D array")
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("probs must lie between 0 and 1")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    learner = UCB1(probs.size, exploration=exploration)
    env = np.random.default_rng(seed + 999)
    pulls = np.empty(int(n_steps), dtype=int)
    rewards = np.empty(int(n_steps), dtype=float)
    for t in range(int(n_steps)):
        arm = learner.select_arm()
        reward = 1.0 if env.random() < probs[arm] else 0.0
        learner.update(arm, reward)
        pulls[t] = arm
        rewards[t] = reward
    return pulls, rewards


class UCB1:
    """UCB1 with a running mean and a confidence bonus per arm.

    counts and means start at 0 for every arm. select_arm()
    returns the first arm never pulled, if any, and otherwise
    the argmax of mean + sqrt(exploration * ln(total pulls) /
    counts). update(arm, reward) folds one observed reward into
    that arm's running mean. upper_bounds() returns the full
    index for every arm. The bonus is only a fair confidence
    width when rewards lie between 0 and 1. update() accepts
    any finite reward and never checks that range, on purpose,
    so the break-it test can show what one out-of-range reward
    does to the arithmetic.
    """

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
        """Return mean plus bonus for each arm (inf if unpulled)."""
        bounds = np.full(self.n_arms, np.inf, dtype=float)
        pulled = self.counts > 0
        if np.any(pulled):
            bonus = np.sqrt(
                self.exploration * np.log(max(self.total, 1)) / self.counts[pulled]
            )
            bounds[pulled] = self.means[pulled] + bonus
        return bounds

    def select_arm(self):
        """Return the arm with the highest upper confidence bound."""
        return int(np.argmax(self.upper_bounds()))

    def update(self, arm, reward):
        """Fold one reward into an arm's running mean."""
        arm = int(arm)
        if not 0 <= arm < self.n_arms:
            raise ValueError("arm is out of range")
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self.counts[arm] += 1
        self.total += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]


if __name__ == "__main__":
    probs = np.array([0.2, 0.5, 0.8])
    pulls, rewards = run_bandit(probs, 2000, seed=0)
    counts = np.bincount(pulls, minlength=probs.size)
    print("Three arms with true reward probabilities 0.2, 0.5, 0.8")
    print(f"pulls per arm after 2000 steps {counts}")
    print(f"average reward {np.mean(rewards):.3f} (pulling at random gives 0.500)")
    print("the learner spends most pulls on the best arm, with a")
    print("steady dribble on the rest as their bonuses regrow")

    learner = UCB1(2)
    learner.update(0, 1.0)
    learner.update(1, 50.0)
    print("\nTwo arms: arm 0 paid 1 on its first pull, arm 1 paid")
    print("a freak 50 on its first pull, a glitch, and pays 0")
    print("on every pull after that. Arm 0 pays 1 nine times out")
    print("of ten in a fixed cycle. Watch the next 100 pulls:")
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
    print(f"pulls wasted on the glitch arm in 100 steps {wasted}")
    print(f"running means {np.round(learner.means, 3)}")
    print("the bonus formula assumes rewards between 0 and 1, so")
    print("a mean of 50 has no honest confidence width at all. The")
    print("learner can only dilute it, one zero at a time, and it")
    print("keeps choosing the bad arm until the average crawls")
    print("back into range. One bad number, faithfully averaged,")
    print("costs dozens of pulls")
