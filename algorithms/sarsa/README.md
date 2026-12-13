# Day 54: SARSA

## Idea

SARSA learns by doing, with no model of the grid. It takes an
action, collects the reward, lands in the next state, and
updates the value of the pair it just used toward that reward
plus the discounted value of the pair it is actually about to
use next: state, action, reward, state, action. Because the
update grades the policy really being followed, exploration
included, SARSA is on-policy, and its numbers are honest
about the behaviour that produced them. Trained epsilon-greedy
from exploring starts on a 4 by 4 grid with a pit next to the
goal, it learns values
close to the hand count and a greedy policy that reaches the
goal in 6 moves without touching the pit.

## Run

```bash
python algorithms/sarsa/impl.py
pytest algorithms/sarsa/test_sarsa.py
```

## Break it

`test_breaks` trains with epsilon set to zero, so the agent
never explores. Every value starts at 0, ties go to the first
action, up, so from wherever an episode starts the agent walks
up to the top row and bumps the wall there. No episode ever
reaches a terminal cell, every update grades a pair against
another zero pair, and after hundreds of episodes every value
is still exactly 0 and the greedy policy points up everywhere.
The same learner with epsilon 0.1 reaches the goal, so the
failure is the missing exploration, not the update rule. An
on-policy learner cannot grade an action it never takes.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/sarsa/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
