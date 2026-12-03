"""Metropolis-Hastings: sample from a distribution you can
score but cannot draw from directly, by walking a chain
whose long-run home is that distribution (numpy only).

The target here is a mixture of two Gaussians, half its
weight at -3 and half at 3, each with unit spread. Its
mean is 0, its variance is 10 (1 from inside each bump
plus 9 from the gap between them), and half its mass
sits on each side of 0. You cannot sample it by inverting
a formula in this file, but you can score any point with
its log density. Metropolis-Hastings turns that score
into samples: propose a point a Gaussian step away from
the current one, accept it with probability equal to the
density ratio (capped at 1), and otherwise stay put and
count the current point again. Steps toward higher
density are always taken, steps downhill are taken just
often enough that, over a long run, the chain spends
time in each region in proportion to its mass. The
proposal width is the whole game. A width of 1.5, about
the size of one bump, crosses the low valley between the
bumps often enough to visit both. A width of 0.05 is
accepted almost every step, which sounds healthy, but
each step is so small that the chain would need a long,
unlikely run of steps in one direction to climb out of
its bump and cross the valley, so in 20000 steps it
never does: it reports one bump as if it were the whole
distribution, with a mean near -3 instead of 0.
Run: python algorithms/metropolis-hastings/impl.py
"""

import numpy as np


def mixture_logpdf(x):
    """Log density of the two-bump target at x.

    The target is 0.5 times a standard Gaussian centered
    at -3 plus 0.5 times one centered at 3. Accepts a
    scalar or an array and returns the log of that
    mixture density, computed with a logsumexp so far
    tail points do not underflow to zero.
    """
    x = np.asarray(x, dtype=float)
    left = -0.5 * (x + 3.0) ** 2
    right = -0.5 * (x - 3.0) ** 2
    top = np.maximum(left, right)
    log_mix = top + np.log(0.5 * np.exp(left - top)
                           + 0.5 * np.exp(right - top))
    return log_mix - 0.5 * np.log(2.0 * np.pi)


class MetropolisHastings:
    """Random-walk Metropolis-Hastings on the mixture target.

    Each step proposes a point a Gaussian step of width
    proposal_scale away from the current point and accepts
    it with probability min(1, exp(new log density minus
    old log density)), which is the plain density ratio
    because the Gaussian proposal is symmetric. Rejected
    steps repeat the current point in the chain, and that
    repetition is what builds the right amount of time in
    each region. All random draws use seed, so runs repeat.
    """

    def __init__(self, proposal_scale=1.5, seed=0):
        if proposal_scale <= 0.0:
            raise ValueError("proposal_scale must be positive")
        self.proposal_scale = float(proposal_scale)
        self.seed = int(seed)

    def sample(self, n_samples=20000, x0=0.0, burn_in=2000):
        """Run the chain and return the kept samples.

        Runs burn_in steps that are thrown away, then keeps
        n_samples steps. Stores the kept draws in
        self.samples_, the share of all proposals accepted
        in self.acceptance_rate_, and the total step count
        in self.n_steps_.
        """
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        if burn_in < 0:
            raise ValueError("burn_in must be at least 0")
        rng = np.random.default_rng(self.seed)
        x = float(x0)
        logp = float(mixture_logpdf(x))
        total = burn_in + n_samples
        kept = np.empty(n_samples, dtype=float)
        accepted = 0
        for step in range(total):
            proposal = x + rng.normal(0.0, self.proposal_scale)
            prop_logp = float(mixture_logpdf(proposal))
            if np.log(rng.random()) < prop_logp - logp:
                x, logp = float(proposal), prop_logp
                accepted += 1
            if step >= burn_in:
                kept[step - burn_in] = x
        self.samples_ = kept
        self.acceptance_rate_ = accepted / total
        self.n_steps_ = total
        return self.samples_


if __name__ == "__main__":
    print("Metropolis-Hastings on a two-bump Gaussian mixture (seed 0)")
    print("target: half its mass at -3, half at 3, mean 0, std 3.162")

    mh = MetropolisHastings(proposal_scale=1.5, seed=0)
    draws = mh.sample(n_samples=20000, x0=0.0, burn_in=2000)
    print(f"\nproposal width 1.5, 20000 kept draws:")
    print(f"acceptance rate = {mh.acceptance_rate_:.3f}")
    print(f"sample mean = {np.mean(draws):.3f} (target 0)")
    print(f"sample std = {np.std(draws):.3f} (target 3.162)")
    print(f"share of draws above 0 = {np.mean(draws > 0):.3f} (target 0.5)")

    print("\nSame target, proposal width 0.05, started at -3:")
    tiny = MetropolisHastings(proposal_scale=0.05, seed=0)
    stuck = tiny.sample(n_samples=20000, x0=-3.0, burn_in=2000)
    print(f"acceptance rate = {tiny.acceptance_rate_:.3f}")
    print(f"sample mean = {np.mean(stuck):.3f} (target 0)")
    print(f"sample std = {np.std(stuck):.3f} (target 3.162)")
    print(f"share of draws above 0 = {np.mean(stuck > 0):.4f} (target 0.5)")
    print("nearly every tiny step is accepted, but the chain never")
    print("crosses the valley, so its draws describe one bump only")
