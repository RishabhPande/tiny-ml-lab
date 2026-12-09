# Day 50: UCB

## Idea

UCB1 is the other classic answer to the explore-or-exploit
problem Thompson sampling took on on Day 49. It keeps the
running mean reward of every arm and adds a bonus,
sqrt(2 ln t / n), that shrinks as an arm is pulled and regrows
slowly while it sits idle. Pull the arm with the highest mean
plus bonus and exploration happens on a schedule, not by luck:
every arm is tried once first, then the best arm takes most
pulls while the rest get a logarithmic dribble. On arms paying
0.2, 0.5, and 0.8 it spends 1867 of 2000 pulls on the best arm,
with no randomness in the learner at all.

## Run

```bash
python algorithms/ucb/impl.py
pytest algorithms/ucb/test_ucb.py
```

## Break it

`test_breaks` gives one arm a single freak reward of 50, a
logging glitch, after which it pays 0 on every pull. The bonus
formula is a confidence width for rewards between 0 and 1, and
nothing in the learner checks that range, so the arm's mean
starts at 50 and can only come back by dilution, one zero at a
time. Over the next 100 steps the learner wastes 53 pulls on
the glitch arm while a good arm paying 1 nine times out of ten
sits idle. The control run, where the same arm's first reward
is an in-range 1, drops it after a handful of pulls. UCB trusts
its inputs completely; one number outside the range its math
assumes costs dozens of pulls before the average forgives it.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/ucb/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
