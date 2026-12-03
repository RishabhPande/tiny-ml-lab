# Day 43: Metropolis-Hastings

## Idea

Metropolis-Hastings samples from a distribution you can
score but cannot draw from directly. The target here is
a mixture of two Gaussians, half its weight at -3 and
half at 3. The sampler walks a chain: propose a point a
Gaussian step away from the current one, accept it with
probability equal to the density ratio capped at 1, and
otherwise stay put and count the current point again.
Over a long run the chain spends time in each region in
proportion to its mass, so plain averages over the draws
estimate averages under the target, even though no draw
ever came from the target formula itself.

## Run

```bash
python algorithms/metropolis-hastings/impl.py
pytest algorithms/metropolis-hastings/test_metropolis_hastings.py
```

## Break it

`test_breaks` sets the proposal width to 0.05 and starts
the chain at -3. Over 95 percent of the steps are
accepted, which looks healthy, but each step is so small
that the chain never crosses the valley to the bump at
3: under 1 percent of its draws are positive against the
target half, its mean sits below -2 against the target
0, and its std is under 1.2 against the target 3.162.
Proposal width is not a detail to leave at a default,
and the acceptance rate cuts both ways: near one can
mean the steps are too small to go anywhere, just as
near zero means they are too wild to land anywhere.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/metropolis-hastings/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
