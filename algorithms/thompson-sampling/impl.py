"""Thompson sampling: learn the best arm by sampling your beliefs

A multi-armed bandit is the simplest explore-or-exploit problem:
several arms pay a reward of 1 with unknown probabilities, and
each step you must pick one arm to pull. Thompson sampling keeps
a Beta distribution over each arm's reward probability, starting
from the flat Beta(1, 1). To choose, it draws one sample from
every arm's posterior and pulls the arm whose sample is largest,
so an arm is pulled in proportion to the probability that it is
best. A reward adds 1 to that arm's alpha, a miss adds 1 to its
beta, and the posteriors sharpen around the truth. On a fixed
set of arms it settles on the best one almost every pull. It
breaks when the world moves: after a few thousand pulls the
posterior is so sure of itself that when two arms quietly swap
probabilities, the new best arm is never sampled, so no evidence
against the old belief can ever arrive (numpy only).
Run: python algorithms/thompson-sampling/impl.py
"""

import numpy as np


def run_bandit(probs, n_steps, seed=0):
    """Run Thompson sampling against Bernoulli arms.

    probs holds the true reward probability of each arm. Returns
    (pulls, rewards): the arm chosen and the reward received at
    each of the n_steps steps. The environment draws use a
    generator seeded separately from the learner, so the same
    seed reproduces the whole run.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("probs must be a non-empty 1D array")
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("probs must lie between 0 and 1")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    learner = ThompsonSampling(probs.size, seed=seed)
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


class ThompsonSampling:
    """Thompson sampling with a Beta posterior on every arm.

    alpha and beta start at 1 for every arm (the flat prior).
    select_arm() draws one sample per posterior and returns the
    argmax. update(arm, reward) folds one observed reward, 1 or
    0, into that arm's posterior. estimated_means() returns the
    posterior mean of each arm. There is no forgetting anywhere
    in this class on purpose, so the break-it test can show what
    a few thousand confident updates do when the arms swap.
    """

    def __init__(self, n_arms, seed=0):
        if int(n_arms) <= 0:
            raise ValueError("n_arms must be positive")
        self.n_arms = int(n_arms)
        self.alpha = np.ones(self.n_arms, dtype=float)
        self.beta = np.ones(self.n_arms, dtype=float)
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.rng = np.random.default_rng(seed)

    def select_arm(self):
        """Draw one sample from each posterior, return the argmax."""
        samples = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, arm, reward):
        """Fold one Bernoulli reward, 1 or 0, into an arm's posterior."""
        arm = int(arm)
        if not 0 <= arm < self.n_arms:
            raise ValueError("arm is out of range")
        if reward not in (0, 1, 0.0, 1.0):
            raise ValueError("reward must be 0 or 1")
        if reward:
            self.alpha[arm] += 1.0
        else:
            self.beta[arm] += 1.0
        self.counts[arm] += 1

    def estimated_means(self):
        """Return the posterior mean reward probability of each arm."""
        return self.alpha / (self.alpha + self.beta)


if __name__ == "__main__":
    probs = np.array([0.2, 0.5, 0.8])
    pulls, rewards = run_bandit(probs, 2000, seed=0)
    counts = np.bincount(pulls, minlength=probs.size)
    print("Three arms with true reward probabilities 0.2, 0.5, 0.8")
    print(f"pulls per arm after 2000 steps {counts}")
    print(f"average reward {np.mean(rewards):.3f} (pulling at random gives 0.500)")
    print("the learner spends almost every pull on the best arm,")
    print("because its posterior sample wins almost every draw")

    learner = ThompsonSampling(2, seed=0)
    env = np.random.default_rng(999)
    fixed = np.array([0.9, 0.1])
    for _ in range(3000):
        arm = learner.select_arm()
        learner.update(arm, 1.0 if env.random() < fixed[arm] else 0.0)
    print(f"\nTwo arms, 0.9 and 0.1, for 3000 steps: counts {learner.counts}")
    print(f"estimated means {np.round(learner.estimated_means(), 3)}")
    swapped = fixed[::-1]
    new_best_pulls = 0
    for _ in range(300):
        arm = learner.select_arm()
        learner.update(arm, 1.0 if env.random() < swapped[arm] else 0.0)
        if arm == int(np.argmax(swapped)):
            new_best_pulls += 1
    print("the arms swap in secret, and over the next 300 steps the")
    print(f"new best arm is pulled {new_best_pulls} times")
    print(f"estimated means are still {np.round(learner.estimated_means(), 3)}")
    print("the posterior is so sharp that the losing arm's sample")
    print("never wins a draw, so it is never pulled, so no evidence")
    print("that the world changed can ever arrive. Confidence built")
    print("on old data becomes blindness to new data")
