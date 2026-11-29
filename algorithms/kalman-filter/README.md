# Day 39: Kalman Filter

## Idea

A Kalman filter tracks a moving target by keeping a state,
here position plus velocity, and an uncertainty for that
state. Each step it predicts the next position from the
motion model, then corrects the prediction with the new
measurement, weighting the two by their uncertainties
through the Kalman gain. Process noise says how much the
velocity itself can change per step, and that one number is
the filter's belief about how surprising the target is
allowed to be.

## Run

```bash
python algorithms/kalman-filter/impl.py
pytest algorithms/kalman-filter/test_kalman_filter.py
```

## Break it

`test_breaks` runs a target east for 30 steps, then turns
it sharply north. With process noise set to 1e-6, the
filter has all but ruled out a velocity change, so after
the turn the estimate keeps sailing east and the mean
error over the next stretch stays above 3.0, even though
the measurements themselves are fairly clean. Raising the
process noise to 0.1 lets the filter believe the turn and
the same mean error drops below 1.0. A tracker that cannot
believe the world changed will lag behind it.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/kalman-filter/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
