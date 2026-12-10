# Day 51: Epsilon-Greedy

## Idea

Epsilon-greedy is the plainest answer to the explore-or-exploit
problem Thompson sampling and UCB took on in cleverer ways on
Days 49 and 50. Keep the running mean reward of every arm.
Most steps, with probability 1 - epsilon, pull the arm with
the best mean so far. The rest of the time, with probability
epsilon, pull an arm uniformly at random. Every arm is tried
once first. With epsilon at 0.1 on arms paying 0.2, 0.5, and
0.8 it spends 1847 of 2000 pulls on the best arm, and the rest
is the fixed one-in-ten exploration tax, which never decays
however sure the learner gets.

## Run

```bash
python algorithms/epsilon-greedy/impl.py
pytest algorithms/epsilon-greedy/test_epsilon-greedy.py
```

## Break it

`test_breaks` sets epsilon to 0, pure greed, and deals the
learner one lucky and one unlucky first pull. Arm 0 pays 1
once, a fluke, then pays 0 on every pull after that. Arm 1
pays 0 on its first pull, then pays 1 nine times out of ten.
Greedy compares a mean of 1 built on the fluke against a mean
of 0 built on the bad luck and picks arm 0. Every pull pays 0
and drags that mean down, 1, 1/2, 1/3, and so on, but a mean
built from one early 1 and a run of 0s stays above 0 forever,
so arm 1 never wins the argmax and never gets the pull that
would correct the record: in the next 100 steps the good arm
is pulled zero times. The control run, the same setup with
epsilon at 0.1, explores its way onto arm 1 quickly and pulls
it most of the time over 1000 steps. No exploration at all
means the first impression is the final verdict, however
lucky it was.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/epsilon-greedy/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
