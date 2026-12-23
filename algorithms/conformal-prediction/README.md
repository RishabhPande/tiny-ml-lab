# Day 64: Conformal Prediction

## Idea

Conformal prediction wraps any model in intervals with
a coverage promise. Fit the model on a training split,
collect the absolute residuals on a separate calibration
split, and take a high quantile of those residuals, with
a small finite sample correction, as the half width.
Every new prediction is then reported plus or minus that
width. At a 10 percent miscoverage rate the interval
covers the truth at least 90 percent of the time, with
no assumptions about the model or the distribution,
only that the future is drawn the same way as the
calibration past. Here a fitted line, calibrated on 400
held out points, covers 92.7 percent of 2000 fresh
points at the 90 percent target.

## Run

```bash
python algorithms/conformal-prediction/impl.py
pytest algorithms/conformal-prediction/test_conformal-prediction.py
```

## Break it

`test_breaks` scores the same line and the same
calibrated width on points from a range the calibration
never saw, where the true curve bends away from the
line. The intervals stay about 0.9 wide while the truth
moves up to about 20 units away, and coverage falls to
20.9 percent, under a quarter of the promised 90. The
promise was never about the model; it was about the
process staying put, and it dies when the process moves.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/conformal-prediction/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
