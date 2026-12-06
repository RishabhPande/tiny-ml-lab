# Day 46: Rejection Sampling

## Idea

Some densities are easy to score point by point but hard to sample
from, because the normalizing constant is unknown. Rejection
sampling needs only the unnormalized density f and a proposal you
can sample, here the uniform distribution on [0, 1]. Pick a
constant M that bounds f everywhere, draw x from the proposal and
u uniform on [0, 1], and keep x when u <= f(x) / M. The kept points
follow the normalized density exactly. The demo target is
f(x) = x^3 (1 - x), a Beta(4, 2) density up to a constant, with
mean 2/3 and its peak at x = 0.75.

## Run

```bash
python algorithms/rejection-sampling/impl.py
pytest algorithms/rejection-sampling/test_rejection_sampling.py
```

## Break it

`test_breaks` sets M to half the true peak of f. That envelope is
invalid, because f rises above it near x = 0.75, so every point
near the peak gets accepted and the accepted density is capped
flat there instead of following the curve. The trap is that the
run looks better, not worse: the acceptance rate goes up. But the
samples are quietly wrong, with the share above 0.6 falling from
the true 0.663 to about 0.57 and the mean dropping with it. An
envelope is a promise that f never exceeds it, and the sampler
has no way to check that promise for you.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/rejection-sampling/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
