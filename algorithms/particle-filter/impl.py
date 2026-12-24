"""Particle filter: track a moving target with a cloud of
guesses instead of one state and one covariance.

Each particle is a full guess at the state, here position
plus velocity in 2D. Every step the particles move along
their own velocities, with a random jitter set by the
process noise, then each particle is weighted by how well
it explains the new measurement: close particles get a big
weight, far ones get almost none. The estimate is the
weighted average, and resampling copies the heavy particles
and drops the light ones, so the cloud stays where the
evidence is. Unlike a Kalman filter the cloud can bend,
split and follow motions no single Gaussian can describe.
The catch is that the jitter is the only way a particle can
change its mind about the velocity: with process noise at
zero the resampled cloud all heads the same way, and when
the target turns sharply no particle turns with it, so the
estimate keeps sailing along the old heading (numpy only).
Run: python algorithms/particle-filter/impl.py
"""

import numpy as np


def make_straight_track(seed=0, n_steps=60, measurement_std=1.0):
    """A target moving in a straight line at a steady pace.

    The target starts at (0, 2) and moves by (0.5, 0.2) each
    step. Measurements are the true positions plus Gaussian
    noise. Returns (true_positions, measurements).
    """
    rng = np.random.default_rng(seed)
    steps = np.arange(n_steps, dtype=float)
    true_positions = np.column_stack(
        [0.5 * steps, 2.0 + 0.2 * steps]
    )
    measurements = true_positions + rng.normal(
        scale=measurement_std, size=true_positions.shape
    )
    return true_positions, measurements


def make_turning_track(seed=0, n_steps=60, measurement_std=0.5):
    """A target that runs east, then turns sharply north.

    The target starts at (0, 0), moves by (1, 0) for the first
    30 steps, then by (0, 1) for the rest. Measurements are
    the true positions plus Gaussian noise. Returns
    (true_positions, measurements).
    """
    rng = np.random.default_rng(seed)
    positions = [np.array([0.0, 0.0])]
    velocity = np.array([1.0, 0.0])
    for step in range(1, n_steps):
        if step == 30:
            velocity = np.array([0.0, 1.0])
        positions.append(positions[-1] + velocity)
    true_positions = np.array(positions)
    measurements = true_positions + rng.normal(
        scale=measurement_std, size=true_positions.shape
    )
    return true_positions, measurements


class ParticleFilter:
    """Particle filter for 2D tracking with a velocity state.

    Each particle holds (x, y, vx, vy). process_noise is the
    standard deviation of the random velocity jitter applied
    at every prediction step: it is the only route by which
    the cloud can take up a new velocity, so a value of zero
    locks the cloud into whatever heading resampling settled
    on. measurement_std is the standard deviation the filter
    assumes for each position measurement, and it sets how
    sharply the weights punish distance from a measurement.
    The filter's own random draws use seed, so runs repeat.
    """

    def __init__(self, n_particles=500, process_noise=0.05,
                 measurement_std=1.0, seed=0):
        if n_particles < 2:
            raise ValueError("n_particles must be at least 2")
        if process_noise < 0:
            raise ValueError("process_noise cannot be negative")
        if measurement_std <= 0:
            raise ValueError("measurement_std must be positive")
        self.n_particles = int(n_particles)
        self.process_noise = float(process_noise)
        self.measurement_std = float(measurement_std)
        self.seed = int(seed)

    def track(self, measurements):
        """Run the filter over a (n, 2) array of measurements.

        Returns the estimated positions as an (n, 2) array,
        the weighted mean of the cloud at each step, and
        stores the final particles in self.particles_ as an
        (n_particles, 4) array of (x, y, vx, vy) rows.
        """
        Z = np.asarray(measurements, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != 2:
            raise ValueError("measurements must be an (n, 2) array")
        rng = np.random.default_rng(self.seed)
        n = self.n_particles
        # Start the cloud on the first measurement, with
        # velocities spread widely: the data will sort out
        # which headings were right.
        particles = np.empty((n, 4))
        particles[:, 0] = Z[0, 0] + rng.normal(scale=0.5, size=n)
        particles[:, 1] = Z[0, 1] + rng.normal(scale=0.5, size=n)
        particles[:, 2] = rng.normal(scale=1.0, size=n)
        particles[:, 3] = rng.normal(scale=1.0, size=n)
        log_w = np.zeros(n)

        estimates = []
        for z in Z:
            # Predict: move along each particle's velocity,
            # then jitter the velocity itself.
            particles[:, 0] += particles[:, 2]
            particles[:, 1] += particles[:, 3]
            particles[:, 2] += rng.normal(
                scale=self.process_noise, size=n
            )
            particles[:, 3] += rng.normal(
                scale=self.process_noise, size=n
            )
            # Update the existing weight with the Gaussian likelihood.
            # Keep relative log weights until the next resampling.
            diff = particles[:, :2] - z
            dist2 = np.sum(diff ** 2, axis=1)
            log_w -= 0.5 * dist2 / self.measurement_std ** 2
            log_w -= log_w.max()
            weights = np.exp(log_w)
            weights /= weights.sum()
            estimates.append(
                np.average(particles[:, :2], axis=0, weights=weights)
            )
            # Resample when the effective sample size drops
            # below half the cloud: copy heavy particles,
            # drop light ones, reset to equal weights.
            ess = 1.0 / np.sum(weights ** 2)
            if ess < n / 2.0:
                positions = (
                    rng.random() + np.arange(n)
                ) / n
                cumulative = np.cumsum(weights)
                indexes = np.searchsorted(cumulative, positions)
                indexes = np.clip(indexes, 0, n - 1)
                particles = particles[indexes]
                log_w = np.zeros(n)
        self.particles_ = particles
        return np.array(estimates)


def _rmse(estimates, truth):
    return float(np.sqrt(np.mean(np.sum((estimates - truth) ** 2, axis=1))))


if __name__ == "__main__":
    truth, measured = make_straight_track(seed=0)
    raw_rmse = _rmse(measured, truth)
    tracker = ParticleFilter(
        n_particles=500, process_noise=0.05, measurement_std=1.0, seed=0
    )
    estimates = tracker.track(measured)
    print("Particle filter on a straight track, noisy measurements (seed 0)")
    print(f"raw measurement RMSE: {raw_rmse:.3f}")
    print(f"filtered RMSE:        {_rmse(estimates, truth):.3f}")
    vx = tracker.particles_[:, 2].mean()
    vy = tracker.particles_[:, 3].mean()
    print(f"cloud mean velocity at the end: ({vx:.2f}, {vy:.2f}), true (0.50, 0.20)")
    print("the cloud keeps the headings the measurements reward")

    print("\nParticle filter on a target that turns sharply north at step 30")
    truth, measured = make_turning_track(seed=0)
    locked = ParticleFilter(
        n_particles=500, process_noise=0.0, measurement_std=0.5, seed=0
    )
    locked_est = locked.track(measured)
    loose = ParticleFilter(
        n_particles=500, process_noise=0.3, measurement_std=0.5, seed=0
    )
    loose_est = loose.track(measured)
    locked_err = np.sqrt(np.sum((locked_est - truth) ** 2, axis=1))
    loose_err = np.sqrt(np.sum((loose_est - truth) ** 2, axis=1))
    print(f"no velocity jitter, mean error after the turn: {locked_err[32:45].mean():.3f}")
    print(f"velocity jitter,    mean error after the turn: {loose_err[32:45].mean():.3f}")
    print("with no jitter no particle can take up the new heading,")
    print("so the whole cloud sails east after the target went north")
