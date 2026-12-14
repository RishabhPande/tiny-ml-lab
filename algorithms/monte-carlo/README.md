# Day 55: Monte Carlo

## Idea

Monte Carlo prediction learns the value of a fixed policy by
playing whole episodes, adding up the discounted rewards that
come back after each state, and averaging those returns. This
file uses the first-visit version: an episode gives each state
at most one sample, the return after its first visit. Episodes
start at random live states, so every state gets sampled. On a
deterministic grid the returns never vary, so the averages land
exactly on the hand count: 0.81, 0.9 and 1 along a corridor to a
goal worth 1, at a discount of 0.9.

## Run

```bash
python algorithms/monte-carlo/impl.py
pytest algorithms/monte-carlo/test_monte-carlo.py
```

## Break it

`test_breaks` points the policy up in every live cell of the
demo grid, so the agent walks to the top row and bumps the wall
there forever. No episode ever ends, every episode is cut off
at the step limit and thrown away whole, because a partial
episode has no return to average, and after hundreds of
episodes every value is still exactly 0. The same method under
a policy that finishes reaches the hand count, so the failure
is the unfinished episodes, not the averaging. A method that
learns from complete episodes alone can learn nothing from one
that never completes.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/monte-carlo/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
