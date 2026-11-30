# Day 40: Particle Filter

## Idea

A particle filter tracks a moving target with a cloud of
guesses, each one a full state, here position plus velocity.
Every step the particles move along their own velocities,
each particle is weighted by how well its position explains
the new measurement, and resampling copies the heavy
particles and drops the light ones. The estimate is the
weighted mean of the cloud. Process noise is the random
velocity jitter applied at each step, and it is the only
way a particle can change its mind about the heading.

## Run

```bash
python algorithms/particle-filter/impl.py
pytest algorithms/particle-filter/test_particle_filter.py
```

## Break it

`test_breaks` runs a target east for 30 steps, then turns
it sharply north. With process noise set to 0.0, no
particle can take up a new heading, so once resampling has
settled the cloud on the eastward run the estimate keeps
sailing east and the mean error over the next stretch
stays above 3.0, even though the measurements themselves
are fairly clean. Raising the process noise to 0.3 gives
particles headings that can turn, and the same mean error
drops below 1.0. A cloud that cannot change its mind
cannot follow a target that changes direction.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/particle-filter/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
