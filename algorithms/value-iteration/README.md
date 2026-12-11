# Day 52: Value Iteration

## Idea

Value iteration is the planning twin of the Q-learning on
Day 20. Give it the model, the reward paid on entering every
state and which states end the episode, and it computes the
best possible value of every state. Start with values at
zero, then sweep: each live state's value becomes the best
over actions of the landing reward plus the discounted value
of the landing state. Repeat until nothing moves. In a
one-row corridor with a goal worth 1 and a discount of 0.9
the values settle at 0.81, 0.9, 1, 0, one factor of the
discount per step of distance, and on a 4 by 4 grid with a
pit next to the goal the greedy policy walks from the top
left corner to the goal in 6 moves without touching the pit.

## Run

```bash
python algorithms/value-iteration/impl.py
pytest algorithms/value-iteration/test_value-iteration.py
```

## Break it

`test_breaks` sets the discount to 0. The cell next to the
goal still backs up to 1, because one step lands on the
reward. Two steps away, no single action lands on the goal,
so every action backs up to 0 and all four tie. The tie goes
to the first action, up, and up in a one-row grid is a wall,
so the greedy policy stays in place: in 20 moves it never
leaves the start cell, while the same corridor at a discount
of 0.9 reaches the goal in 3 moves. A discount of zero is a
planner that can only see the reward it is already standing
next to, and everything further away might as well not exist.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/value-iteration/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
