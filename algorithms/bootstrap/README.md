# Day 48: Bootstrap

## Idea

You have one sample and no formula for the standard error of the
statistic you care about. The bootstrap treats the sample as if it
were the population: draw a new sample of the same size, with
replacement, from the data you already have, compute the statistic
on that resample, and repeat a few thousand times. The spread of
those replicates is the estimated standard error, and their
percentiles give a confidence interval. For a mean of 200 normal
draws it lands right next to the formula standard error, with no
formula of its own.

## Run

```bash
python algorithms/bootstrap/impl.py
pytest algorithms/bootstrap/test_bootstrap.py
```

## Break it

`test_breaks` asks for the maximum instead of the mean, on 100
draws from Uniform(0, 1), where the true upper limit is 1.0. Every
resample is built only from values already in the data, so no
bootstrap maximum can ever beat the sample maximum, and about 63
percent of them simply equal it, because the single largest point
only has to be drawn once. The bootstrap distribution is a spike
at the sample max, the percentile interval tops out there, and the
true limit 1.0 sits above the whole interval. More resamples do
not help: values above the sample maximum were never observed, so
they are never there to be drawn. Resampling can price the noise
in what you saw, it cannot say anything about what you did not.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/bootstrap/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
