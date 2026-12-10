"""Epsilon-greedy: learn the best arm by flipping a biased coin

A multi-armed bandit is the simplest explore-or-exploit problem:
several arms pay a reward of 1 with unknown probabilities, and
each step you must pick one arm to pull. Epsilon-greedy is the
plainest answer anyone has come up with. Keep the running mean
reward of every arm. Most steps, with probability 1 - epsilon,
pull the arm with the best mean so far. The rest of the time,
with probability epsilon, pull an arm uniformly at random and
see what happens. Every arm is tried once first, so each mean
starts from at least one real pull. With epsilon at 0.1 the
learner finds the best arm quickly and spends most pulls on it,
at the price of a steady trickle of random pulls that never
stops, because epsilon never decays. The sharper failure sits
at the other end of the dial. Set epsilon to 0 and the learner
is pure greed: it never explores at all. One lucky first pull
on a bad arm and one unlucky first pull on the good arm is all
it takes. The bad arm's mean starts at 1, the good arm's at 0,
and greedy pulls the bad arm forever. Every pull pays 0 and
drags that mean down, 1, 1/2, 1/3, 1/4, but a mean built from
one early 1 and a run of 0s stays above 0 forever, so the good
arm, sitting at exactly 0, never wins the argmax and never
gets the pull that would correct the record (numpy only).
Run: python algorithms/epsilon-greedy/impl.py
"""

import numpy as np


def run_bandit(probs, n_steps, seed=0, epsilon=0.1):
    """Run epsilon-greedy against Bernoulli arms.

    probs holds the true reward probability of each arm. Returns
    (pulls, rewards): the arm chosen and the reward received at
    each of the n_steps steps. The learner draws its exploration
    coin flips from a generator seeded from seed, and the
    environment draws use a generator seeded separately, so the
    same seed reproduces the whole run.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("probs must be a non-empty 1D array")
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("probs must lie between 0 and 1")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    learner = EpsilonGreedy(probs.size, epsilon=epsilon, seed=seed)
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


class EpsilonGreedy:
    """Epsilon-greedy with a running mean reward per arm.

    counts and means start at 0 for every arm. select_arm()
    returns the first arm never pulled, if any. Otherwise it
    draws one uniform number: below epsilon it returns a uniform
    random arm, and at or above epsilon it returns the argmax
    of the running means, with ties going to the lowest index.
    update(arm, reward) folds one observed reward into that
    arm's running mean. epsilon is fixed for the life of the
    learner and never decays, on purpose, and epsilon = 0 is
    allowed, on purpose, so the break-it test can show what
    pure greed does with one lucky and one unlucky first pull.
    """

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
        """Return an arm: explore at random, else take the best mean."""
        unpulled = np.flatnonzero(self.counts == 0)
        if unpulled.size:
            return int(unpulled[0])
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.means))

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
    pulls, rewards = run_bandit(probs, 2000, seed=0, epsilon=0.1)
    counts = np.bincount(pulls, minlength=probs.size)
    print("Three arms with true reward probabilities 0.2, 0.5, 0.8")
    print(f"pulls per arm after 2000 steps {counts}")
    print(f"average reward {np.mean(rewards):.3f} (pulling at random gives 0.500)")
    print("the learner spends most pulls on the best arm, and the")
    print("rest is the fixed one-in-ten random exploration tax")

    learner = EpsilonGreedy(2, epsilon=0.0, seed=0)
    learner.update(0, 1.0)
    learner.update(1, 0.0)
    print("\nTwo arms, epsilon set to 0, pure greed. Arm 0 paid 1")
    print("on its first pull and pays 0 on every pull after that.")
    print("Arm 1 paid 0 on its first pull and pays 1 nine times")
    print("out of ten in a fixed cycle. Watch the next 100 pulls:")
    cycle = [1.0] * 9 + [0.0]
    used = 0
    good_pulls = 0
    for _ in range(100):
        arm = learner.select_arm()
        if arm == 1:
            reward = cycle[used % len(cycle)]
            used += 1
            good_pulls += 1
        else:
            reward = 0.0
        learner.update(arm, reward)
    print(f"pulls of the good arm in 100 steps {good_pulls}")
    print(f"running means {np.round(learner.means, 3)}")
    print("arm 0's mean is 1 over 101 pulls and falling, but it")
    print("stays above arm 1's 0 forever, so greed never gives")
    print("the good arm the one pull that would expose the fluke.")
    print("No exploration at all means the first impression is")
    print("the final verdict, however lucky it was")
