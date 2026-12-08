# Day 49: Thompson Sampling

## Idea

A multi-armed bandit is the explore-or-exploit problem in its
purest form: each arm pays a reward of 1 with an unknown
probability, and every step you must pick one arm to pull.
Thompson sampling keeps a Beta distribution over each arm's
reward probability, starting flat at Beta(1, 1). To choose, it
samples one value from every posterior and pulls the arm whose
sample is largest, so each arm is pulled in proportion to the
probability that it is the best one. Rewards add to alpha,
misses add to beta, and the posteriors sharpen around the truth.
On arms paying 0.2, 0.5, and 0.8 it spends 1984 of 2000 pulls
on the best arm, with no tuning knob to set.

## Run

```bash
python algorithms/thompson-sampling/impl.py
pytest algorithms/thompson-sampling/test_thompson_sampling.py
```

## Break it

`test_breaks` runs two arms paying 0.9 and 0.1 for 3000 steps,
then swaps their probabilities in secret. The learner has pulled
the good arm more than 2900 times, so its posterior is a spike:
the arm it now wrongly believes is bad has a sample that
essentially never beats a near-certain draw built on thousands
of old wins. Over the next 300 steps the new best arm is pulled
zero times, and because it is never pulled, no reward from it
can ever correct the belief. The estimated means still rank the
now-worse arm first. Thompson sampling has no forgetting, so
confidence built on old data becomes blindness to new data. In
a stationary world that confidence is the whole point; in a
world that moves, it is the failure.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/thompson-sampling/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
