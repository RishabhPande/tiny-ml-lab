"""Hamiltonian Monte Carlo: sample from a distribution
you can score and differentiate, by letting a pretend
particle glide along the score before you accept or
reject where it lands (numpy only).

The target here is a pair of standard Gaussians with
correlation 0.8. Its log density is a bowl whose slope
at any point is minus the inverse covariance times the
point, so the gradient is known in closed form.
Hamiltonian Monte Carlo, or HMC, uses that slope the
way Metropolis-Hastings cannot. Each step draws a fresh
random momentum, then runs a short leapfrog simulation
of a particle pulled downhill by the gradient and
carrying kinetic energy from its momentum. Because the
simulation nearly conserves total energy, the point it
reaches is accepted with high probability even when it
is far from the start, so the chain takes long, directed
trips instead of a random walk. With a step size of
0.25 and 10 leapfrog steps per proposal, 4000 kept
draws recover the target means, variances and
correlation closely, at an acceptance rate above 0.9.
The step size is the fragile part. At a step size of
2.5 the leapfrog steps overshoot so far that the
simulated energy is wildly wrong, almost every proposal
is rejected, and the chain sits at its starting point
repeating it: the draws report a variance near zero
against the target 1. A bigger step is not a faster
sampler here, it is no sampler at all.
Run: python algorithms/hamiltonian-monte-carlo/impl.py
"""

import numpy as np

RHO = 0.8
COV = np.array([[1.0, RHO], [RHO, 1.0]])
PRECISION = np.linalg.inv(COV)


def target_logpdf(x):
    """Log density of the correlated Gaussian at x.

    The target is a zero-mean Gaussian with covariance
    [[1, 0.8], [0.8, 1]]. Returns the log density up to
    the normalizing constant, which is all HMC needs,
    since only differences of log density ever enter
    the accept test.
    """
    x = np.asarray(x, dtype=float)
    return -0.5 * float(x @ PRECISION @ x)


def target_grad_logpdf(x):
    """Gradient of the target log density at x.

    For a zero-mean Gaussian the gradient of the log
    density is minus the precision matrix times x.
    This slope is what pulls the leapfrog particle
    along the bowl instead of letting it wander.
    """
    x = np.asarray(x, dtype=float)
    return -PRECISION @ x


class HamiltonianMonteCarlo:
    """Hamiltonian Monte Carlo on the correlated Gaussian.

    Each proposal draws a fresh standard Gaussian
    momentum, runs n_leapfrog leapfrog steps of size
    step_size along the gradient, and accepts the end
    point with probability min(1, exp(old total energy
    minus new total energy)), where total energy is
    minus the log density plus half the squared
    momentum. Leapfrog steps are volume preserving and
    reversible, so no correction term is needed beyond
    that energy difference. All random draws use seed,
    so runs repeat.
    """

    def __init__(self, step_size=0.25, n_leapfrog=10, seed=0):
        if step_size <= 0.0:
            raise ValueError("step_size must be positive")
        if n_leapfrog < 1:
            raise ValueError("n_leapfrog must be at least 1")
        self.step_size = float(step_size)
        self.n_leapfrog = int(n_leapfrog)
        self.seed = int(seed)

    def _leapfrog(self, x, p):
        """Run the leapfrog simulation and return the end point.

        A half step of momentum, then alternating full
        steps of position and momentum along the gradient,
        then a closing half step of momentum. Returns the
        final position and momentum.
        """
        x = x.copy()
        p = p + 0.5 * self.step_size * target_grad_logpdf(x)
        for step in range(self.n_leapfrog):
            x = x + self.step_size * p
            grad = target_grad_logpdf(x)
            if step < self.n_leapfrog - 1:
                p = p + self.step_size * grad
        p = p + 0.5 * self.step_size * target_grad_logpdf(x)
        return x, p

    def sample(self, n_samples=4000, x0=None, burn_in=1000):
        """Run the chain and return the kept draws.

        Runs burn_in proposals that are thrown away, then
        keeps n_samples proposals as an array of shape
        (n_samples, 2). Stores the kept draws in
        self.samples_, the share of all proposals accepted
        in self.acceptance_rate_, and the total proposal
        count in self.n_steps_.
        """
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        if burn_in < 0:
            raise ValueError("burn_in must be at least 0")
        rng = np.random.default_rng(self.seed)
        x = np.zeros(2) if x0 is None else np.asarray(x0, dtype=float).copy()
        total = burn_in + n_samples
        kept = np.empty((n_samples, 2), dtype=float)
        accepted = 0
        for step in range(total):
            p0 = rng.normal(size=2)
            x_new, p_new = self._leapfrog(x, p0)
            current_energy = -target_logpdf(x) + 0.5 * float(p0 @ p0)
            new_energy = -target_logpdf(x_new) + 0.5 * float(p_new @ p_new)
            if np.log(rng.random()) < current_energy - new_energy:
                x = x_new
                accepted += 1
            if step >= burn_in:
                kept[step - burn_in] = x
        self.samples_ = kept
        self.acceptance_rate_ = accepted / total
        self.n_steps_ = total
        return self.samples_


if __name__ == "__main__":
    print("Hamiltonian Monte Carlo on a correlated Gaussian (seed 0)")
    print("target: two standard Gaussians, correlation 0.8")

    hmc = HamiltonianMonteCarlo(step_size=0.25, n_leapfrog=10, seed=0)
    draws = hmc.sample(n_samples=4000, burn_in=1000)
    print("\nstep size 0.25, 10 leapfrog steps, 4000 kept draws:")
    print(f"acceptance rate = {hmc.acceptance_rate_:.3f}")
    print(f"sample mean = {np.mean(draws, axis=0).round(3)} (target [0, 0])")
    print(f"sample var = {np.var(draws, axis=0).round(3)} (target [1, 1])")
    print(f"sample corr = {np.corrcoef(draws.T)[0, 1]:.3f} (target 0.8)")

    print("\nSame target, step size 2.5:")
    wild = HamiltonianMonteCarlo(step_size=2.5, n_leapfrog=10, seed=0)
    stuck = wild.sample(n_samples=4000, burn_in=1000)
    print(f"acceptance rate = {wild.acceptance_rate_:.3f}")
    print(f"sample var = {np.var(stuck, axis=0).round(3)} (target [1, 1])")
    print("the leapfrog steps overshoot, the energy check rejects")
    print("nearly every proposal, and the chain repeats its start")
