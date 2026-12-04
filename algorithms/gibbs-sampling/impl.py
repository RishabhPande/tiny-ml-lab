"""Gibbs sampling: sample a joint distribution one
variable at a time, each draw conditioned on the latest
values of the rest (numpy only).

The target here is a pair of standard Gaussians with
correlation rho. Neither variable can be drawn jointly
by a formula in this file, but each conditional is a
plain Gaussian: given y, x is normal with mean rho
times y and variance 1 minus rho squared, and given x,
y is the mirror image. Gibbs sampling cycles through
those conditionals, always using the freshest value of
the other variable, and the pairs it visits settle into
the joint distribution. At rho 0.5 the conditional
spread is wide, each sweep moves a long way, and 20000
sweeps recover the target means, variances and
correlation closely. The catch is the conditional
spread itself: it shrinks as rho nears 1. At rho 0.999
the conditional standard deviation is about 0.045, so
each sweep nudges the chain by a few hundredths, and
successive draws are near copies of each other. In
2000 sweeps from the origin the chain has lag-1
autocorrelation above 0.99, its sample variance is
under half the target 1, and its mean is off by more
than 0.7. The draws look plentiful and the correlation
even looks right, but they carry the information of a
handful of independent points. Gibbs sampling does
not fail loudly on strongly correlated variables, it
fails quietly, by crawling.
Run: python algorithms/gibbs-sampling/impl.py
"""

import numpy as np


class GibbsSampler:
    """Gibbs sampler for two correlated standard Gaussians.

    Each sweep draws x from its conditional given the
    current y, then draws y from its conditional given
    the new x. Both conditionals are Gaussian with mean
    rho times the other variable and variance 1 minus
    rho squared. All random draws use seed, so runs
    repeat.
    """

    def __init__(self, rho=0.5, seed=0):
        if not -1.0 < rho < 1.0:
            raise ValueError("rho must lie between -1 and 1")
        self.rho = float(rho)
        self.seed = int(seed)

    def sample(self, n_samples=20000, x0=0.0, y0=0.0, burn_in=2000):
        """Run the chain and return the kept pairs.

        Runs burn_in sweeps that are thrown away, then
        keeps n_samples sweeps as an array of shape
        (n_samples, 2). Stores the kept draws in
        self.samples_ and the lag-1 autocorrelation of
        the x draws in self.lag1_autocorr_.
        """
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2")
        if burn_in < 0:
            raise ValueError("burn_in must be at least 0")
        rng = np.random.default_rng(self.seed)
        sd = float(np.sqrt(1.0 - self.rho ** 2))
        x, y = float(x0), float(y0)
        total = burn_in + n_samples
        kept = np.empty((n_samples, 2), dtype=float)
        for step in range(total):
            x = rng.normal(self.rho * y, sd)
            y = rng.normal(self.rho * x, sd)
            if step >= burn_in:
                kept[step - burn_in] = (x, y)
        self.samples_ = kept
        xs = kept[:, 0]
        self.lag1_autocorr_ = float(np.corrcoef(xs[:-1], xs[1:])[0, 1])
        return kept


if __name__ == "__main__":
    good = GibbsSampler(rho=0.5, seed=0)
    draws = good.sample(n_samples=20000, x0=0.0, y0=0.0, burn_in=2000)
    print(f"rho = 0.5, 20000 draws after 2000 burn-in sweeps")
    print(f"sample mean: {np.mean(draws, axis=0).round(3)} (target [0, 0])")
    print(f"sample var:  {np.var(draws, axis=0).round(3)} (target [1, 1])")
    print(f"sample corr: {np.corrcoef(draws.T)[0, 1]:.3f} (target 0.5)")
    print(f"lag-1 autocorr of x: {good.lag1_autocorr_:.3f}")
    stuck = GibbsSampler(rho=0.999, seed=0)
    crawls = stuck.sample(n_samples=2000, x0=0.0, y0=0.0, burn_in=0)
    print(f"rho = 0.999, 2000 draws, no burn-in")
    print(f"sample mean: {np.mean(crawls, axis=0).round(3)} (target [0, 0])")
    print(f"sample var:  {np.var(crawls, axis=0).round(3)} (target [1, 1])")
    print(f"lag-1 autocorr of x: {stuck.lag1_autocorr_:.3f} (near copies, not new information)")
