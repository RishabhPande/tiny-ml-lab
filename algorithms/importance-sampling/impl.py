"""Importance Sampling: estimate a rare-event probability by sampling
from the wrong distribution on purpose

Plain Monte Carlo estimates P(Z > 4) for a standard normal Z by
drawing from the normal itself, but the event happens about 3 times
in 100,000 draws, so a run of 20,000 draws usually sees it zero
times and reports a probability of exactly 0. Importance sampling
draws instead from a proposal distribution q that visits the rare
region often, here a normal centered at 4, and corrects each draw
with the weight w(x) = p(x) / q(x), the ratio of the target density
to the proposal density. The weighted average of the event
indicator is an unbiased estimate of the true probability, as long
as the proposal actually covers the region that matters. The demo
estimates P(Z > 4), whose true value is 0.5 * erfc(4 / sqrt(2)),
about 3.167e-05 (numpy only).
Run: python algorithms/importance-sampling/impl.py
"""

import math

import numpy as np

# The rare event: a standard normal draw above this cutoff.
CUTOFF = 4.0
# True P(Z > 4) for Z standard normal: 0.5 * erfc(4 / sqrt(2)).
TRUE_TAIL = 0.5 * math.erfc(CUTOFF / math.sqrt(2.0))


def normal_pdf(x, mean=0.0, sd=1.0):
    """The normal density with the given mean and sd, at x."""
    x = np.asarray(x, dtype=float)
    z = (x - mean) / sd
    return np.exp(-0.5 * z ** 2) / (sd * math.sqrt(2.0 * math.pi))


class ImportanceSampler:
    """Estimate P(Z > CUTOFF) by sampling from a shifted normal.

    Draws come from a normal with the given proposal_mean and
    proposal_sd. Each draw x gets weight p(x) / q(x), where p is
    the standard normal density and q is the proposal density, and
    the estimate is the average of indicator(x > CUTOFF) * w(x).
    Any proposal mean is accepted here on purpose, so the break-it
    test can show what a proposal that never visits the rare region
    does to the estimate.
    """

    def __init__(self, proposal_mean=4.0, proposal_sd=1.0, seed=0):
        if proposal_sd <= 0.0:
            raise ValueError("proposal_sd must be positive")
        self.proposal_mean = float(proposal_mean)
        self.proposal_sd = float(proposal_sd)
        self.seed = int(seed)

    def estimate(self, n_samples=20000):
        """Return the importance sampling estimate of P(Z > 4).

        Also stores, in self.ess_ and self.max_weight_share_, the
        effective sample size and the largest single share of the
        weights on the draws that land in the event region. Only
        those draws enter the estimate, so their weight spread is
        what decides whether the number rests on many draws or on
        a lucky few.
        """
        rng = np.random.default_rng(self.seed)
        x = rng.normal(self.proposal_mean, self.proposal_sd, n_samples)
        weights = normal_pdf(x) / normal_pdf(
            x, self.proposal_mean, self.proposal_sd
        )
        hits = (x > CUTOFF).astype(float)
        estimate = float(np.mean(hits * weights))
        hit_weights = weights[x > CUTOFF]
        if hit_weights.size:
            total = float(np.sum(hit_weights))
            self.ess_ = total ** 2 / float(np.sum(hit_weights ** 2))
            self.max_weight_share_ = float(np.max(hit_weights)) / total
        else:
            self.ess_ = 0.0
            self.max_weight_share_ = 0.0
        return estimate


if __name__ == "__main__":
    print(f"Estimating P(Z > {CUTOFF:.0f}) for a standard normal (seed 0)")
    print(f"true value {TRUE_TAIL:.4e}")

    rng = np.random.default_rng(0)
    naive_draws = rng.standard_normal(20000)
    naive = float(np.mean(naive_draws > CUTOFF))
    print(f"\nplain Monte Carlo, 20000 draws from the target itself")
    print(f"estimate {naive:.4e} "
          f"({int(np.sum(naive_draws > CUTOFF))} hits in 20000 draws)")

    good = ImportanceSampler(proposal_mean=4.0, proposal_sd=1.0, seed=0)
    est = good.estimate(20000)
    print(f"\nproposal centered on the event, N(4, 1)")
    print(f"estimate {est:.4e}, relative error "
          f"{abs(est - TRUE_TAIL) / TRUE_TAIL:.3f}")
    print(f"effective sample size {good.ess_:.0f} among the draws in "
          f"the event region, largest weight share "
          f"{good.max_weight_share_:.4f}")

    bad = ImportanceSampler(proposal_mean=-4.0, proposal_sd=1.0, seed=0)
    bad_est = bad.estimate(20000)
    print(f"\nproposal shifted the wrong way, N(-4, 1)")
    print(f"estimate {bad_est:.4e}")
    print("the proposal never visits the region above 4, so every")
    print("indicator is zero and the estimate is exactly zero, with")
    print("nothing in the output to warn that a whole region of the")
    print("target was never sampled at all")
