"""Bootstrap: get error bars by resampling your own data

You have one sample and no formula for the standard error of the
statistic you care about. The bootstrap pretends the sample is the
population: draw a new sample of the same size, with replacement,
from the data you already have, compute the statistic on that
resample, and repeat a few thousand times. The spread of those
replicates is the estimated standard error, and their percentiles
give a confidence interval, with no distributional formula at all.
It works well for smooth statistics like a mean or a median. It
cannot invent values it never saw, which is exactly where it
breaks: for an extreme statistic like the maximum, every resample
max is at most the sample max, so the bootstrap distribution sits
on and below a value the true parameter sits above (numpy only).
Run: python algorithms/bootstrap/impl.py
"""

import numpy as np


def bootstrap_replicates(data, statistic, n_resamples=2000, seed=0):
    """Return the statistic computed on each resample of the data.

    Each resample draws len(data) values with replacement from
    data, using a generator seeded by seed, and statistic is any
    callable that takes a 1D array and returns a number.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 1 or data.size == 0:
        raise ValueError("data must be a non-empty 1D array")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    out = np.empty(int(n_resamples), dtype=float)
    for i in range(int(n_resamples)):
        idx = rng.integers(0, data.size, data.size)
        out[i] = float(statistic(data[idx]))
    return out


class Bootstrap:
    """Bootstrap standard errors and percentile intervals.

    Holds one sample and a fixed seed. replicates() returns the
    bootstrap distribution of a statistic, standard_error() is
    its standard deviation, and percentile_ci() returns the
    central interval at the given level. Any statistic is
    accepted here on purpose, so the break-it test can show what
    happens when the statistic is the sample maximum, a value the
    resamples can match but can never beat.
    """

    def __init__(self, data, seed=0):
        data = np.asarray(data, dtype=float)
        if data.ndim != 1 or data.size == 0:
            raise ValueError("data must be a non-empty 1D array")
        self.data = data
        self.seed = int(seed)

    def replicates(self, statistic, n_resamples=2000):
        """Return bootstrap replicates of statistic on this data."""
        return bootstrap_replicates(
            self.data, statistic, n_resamples=n_resamples, seed=self.seed
        )

    def standard_error(self, statistic, n_resamples=2000):
        """Return the bootstrap standard error of statistic."""
        reps = self.replicates(statistic, n_resamples=n_resamples)
        return float(np.std(reps, ddof=1))

    def percentile_ci(self, statistic, n_resamples=2000, level=0.95):
        """Return the (low, high) percentile interval for statistic."""
        if not 0.0 < level < 1.0:
            raise ValueError("level must be between 0 and 1")
        reps = self.replicates(statistic, n_resamples=n_resamples)
        tail = (1.0 - level) / 2.0
        low, high = np.percentile(reps, [100.0 * tail, 100.0 * (1.0 - tail)])
        return float(low), float(high)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    sample = rng.normal(5.0, 2.0, 200)

    boot = Bootstrap(sample, seed=0)
    se = boot.standard_error(np.mean, n_resamples=2000)
    formula_se = float(np.std(sample, ddof=1) / np.sqrt(sample.size))
    low, high = boot.percentile_ci(np.mean, n_resamples=2000)
    print("Sample of 200 draws from N(5, 2), seed 0")
    print(f"sample mean {np.mean(sample):.3f}")
    print(f"bootstrap standard error of the mean {se:.3f}")
    print(f"formula standard error of the mean   {formula_se:.3f}")
    print(f"95 percent percentile interval ({low:.3f}, {high:.3f})")
    print("the interval covers the true mean 5.0, and the bootstrap")
    print("standard error lands next to the formula value, with no")
    print("formula of its own")

    uniform = rng.uniform(0.0, 1.0, 100)
    sample_max = float(np.max(uniform))
    boot_max = Bootstrap(uniform, seed=0)
    reps = boot_max.replicates(np.max, n_resamples=2000)
    m_low, m_high = boot_max.percentile_ci(np.max, n_resamples=2000)
    share_at_max = float(np.mean(reps == sample_max))
    print(f"\nSample of 100 draws from Uniform(0, 1), true upper limit 1.0")
    print(f"sample maximum {sample_max:.4f}")
    print(f"share of bootstrap maxima equal to the sample max {share_at_max:.3f}")
    print(f"largest bootstrap maximum {np.max(reps):.4f}")
    print(f"95 percent percentile interval ({m_low:.4f}, {m_high:.4f})")
    print("no resample can contain a value above the sample maximum,")
    print("so no bootstrap maximum ever beats it, most of them simply")
    print("equal it, and the interval tops out at a value the true")
    print("limit 1.0 sits above. The resamples hold no information")
    print("about what was never observed")
