"""Rejection Sampling: draws from a density you can only evaluate

Some densities are easy to score point by point but hard to sample
from directly, because the normalizing constant is unknown or the
inverse CDF has no closed form. Rejection sampling needs only an
unnormalized density f(x) and a proposal you can sample, here the
uniform distribution on [0, 1]. Pick an envelope constant M that
bounds f everywhere. Draw x from the proposal, draw u uniform on
[0, 1], and keep x when u <= f(x) / M. The kept points follow the
normalized density exactly, and the price is waste: the acceptance
rate is the area under f divided by M, so a loose envelope throws
most draws away. The demo target is f(x) = x^3 (1 - x) on [0, 1],
which is a Beta(4, 2) density up to a constant, with mean 2/3
(numpy only).
Run: python algorithms/rejection-sampling/impl.py
"""

import numpy as np

# The demo target on [0, 1]: f(x) = x^3 (1 - x). Its integral is
# 1/20, so the normalized density is 20 x^3 (1 - x), a Beta(4, 2)
# with mean 4/6 and variance 8 / (36 * 7).
TRUE_MEAN = 4.0 / 6.0
TRUE_VAR = 8.0 / (36.0 * 7.0)
# f peaks at x = 3/4, where f(3/4) = 27/256.
TRUE_MAX = 27.0 / 256.0


def unnorm_density(x):
    """The unnormalized target f(x) = x^3 (1 - x) on [0, 1]."""
    x = np.asarray(x, dtype=float)
    return np.where((x >= 0.0) & (x <= 1.0), x ** 3 * (1.0 - x), 0.0)


class RejectionSampler:
    """Rejection sampling from unnorm_density with a uniform proposal.

    envelope is the constant M in the accept rule u <= f(x) / M.
    The sampler is exact only when M >= max f. A smaller M is
    accepted here on purpose, so the break-it test can show what
    an invalid envelope does to the samples.
    """

    def __init__(self, envelope=TRUE_MAX, seed=0):
        if envelope <= 0.0:
            raise ValueError("envelope must be positive")
        self.envelope = float(envelope)
        self.seed = int(seed)

    def sample(self, n_samples=4000):
        """Draw n_samples points and return them as an array.

        Also stores the acceptance rate in self.acceptance_rate_
        and the total number of proposals tried in self.n_tries_.
        """
        rng = np.random.default_rng(self.seed)
        kept = []
        tries = 0
        while len(kept) < n_samples:
            x = rng.random()
            u = rng.random()
            tries += 1
            if u <= float(unnorm_density(x)) / self.envelope:
                kept.append(x)
        self.n_tries_ = tries
        self.acceptance_rate_ = n_samples / tries
        return np.array(kept)


if __name__ == "__main__":
    print("Rejection sampling from f(x) = x^3 (1 - x) on [0, 1] (seed 0)")
    print(f"true mean {TRUE_MEAN:.4f}, true variance {TRUE_VAR:.4f}")

    good = RejectionSampler(envelope=TRUE_MAX, seed=0)
    draws = good.sample(4000)
    print(f"\nvalid envelope M = {TRUE_MAX:.4f} (the true peak)")
    print(f"sample mean {draws.mean():.4f}, sample variance {draws.var():.4f}")
    print(f"acceptance rate {good.acceptance_rate_:.3f} "
          f"({good.n_tries_} proposals for 4000 samples)")
    print(f"share of samples above 0.6: {float(np.mean(draws > 0.6)):.3f} "
          f"(true value 0.663)")

    bad = RejectionSampler(envelope=0.5 * TRUE_MAX, seed=0)
    clipped = bad.sample(4000)
    print(f"\ninvalid envelope M = {0.5 * TRUE_MAX:.4f} (half the true peak)")
    print(f"sample mean {clipped.mean():.4f}, sample variance {clipped.var():.4f}")
    print(f"acceptance rate {bad.acceptance_rate_:.3f} "
          f"(higher, and that is the trap)")
    print(f"share of samples above 0.6: {float(np.mean(clipped > 0.6)):.3f}")
    print("the too-low envelope accepts everything near the peak, so the")
    print("peak is flattened to the cap and the samples are quietly wrong")
