# Day 47: Importance Sampling

## Idea

Plain Monte Carlo estimates P(Z > 4) for a standard normal by
drawing from the normal itself, but the event happens about 3
times in 100,000 draws, so a run of 20,000 draws usually sees it
zero times and reports a probability of exactly 0. Importance
sampling draws instead from a proposal that visits the rare region
often, here a normal centered at 4, and corrects each draw with
the weight w(x) = p(x) / q(x), the ratio of the target density to
the proposal density. The weighted average of the event indicator
estimates the true probability, about 3.167e-05, as long as the
proposal covers the region that matters.

## Run

```bash
python algorithms/importance-sampling/impl.py
pytest algorithms/importance-sampling/test_importance_sampling.py
```

## Break it

`test_breaks` shifts the proposal the wrong way, to N(-4, 1). That
proposal essentially never produces a draw above 4, so every event
indicator is zero and the estimate comes out as exactly 0.0. There
is no error bar and no warning: the sampler cannot report on a
region it never visited. More samples do not fix it, because the
missing region stays missing. A proposal has to put mass wherever
the target quantity gets its value, and when it does not, the
failure is silent and total.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/importance-sampling/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
