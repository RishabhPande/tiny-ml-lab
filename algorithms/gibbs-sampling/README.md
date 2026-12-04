# Day 44: Gibbs Sampling

## Idea

Gibbs sampling draws from a joint distribution one variable at a time. The target here is a pair of standard Gaussians with correlation rho. Each conditional is a plain Gaussian, mean rho times the other variable and variance 1 minus rho squared, so the sampler cycles through the two conditionals, always using the freshest value of the other variable, and the pairs it visits settle into the joint distribution.

## Run

```bash
python algorithms/gibbs-sampling/impl.py
pytest algorithms/gibbs-sampling/test_gibbs_sampling.py
```

## Break it

`test_breaks` sets rho to 0.999. The conditional standard deviation shrinks to about 0.045, so each sweep nudges the chain by a few hundredths and successive draws are near copies of each other. In 2000 draws the lag-1 autocorrelation sits above 0.99, the sample variance is under half the target 1, and the mean is off by more than 0.7. Gibbs sampling does not fail loudly on strongly correlated variables. It fails quietly, by crawling, and a long-looking run can carry the information of a handful of independent points.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/gibbs-sampling/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
