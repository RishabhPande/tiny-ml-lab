# Day 53: Policy Iteration

## Idea

Policy iteration is value iteration's other half, split into
two steps that take turns. Policy evaluation holds one policy
fixed and computes exactly what it is worth: sweep each live
state's value to the reward that policy collects next plus
the discounted value of where it lands, until the numbers
stop moving. Policy improvement then checks every state for
an action that beats the current one, judging by those exact
values, and switches wherever one does. When a full pass
changes nothing, the policy is optimal, and the method can
say so outright instead of stopping on a tolerance. On a 4 by
4 grid with a pit next to the goal it settles in a handful of
rounds, and the policy walks from the top left corner to the
goal in 6 moves without touching the pit.

## Run

```bash
python algorithms/policy-iteration/impl.py
pytest algorithms/policy-iteration/test_policy-iteration.py
```

## Break it

`test_breaks` plans on a model of the same grid that leaves
the pit out: in the planner's rewards the pit cell pays 0 and
ends nothing. Policy iteration does its job perfectly on that
model and certifies a shortest path that runs down the left
column and along the bottom row, passing through the pit cell
on the way to the goal. Followed on the real grid, where that
cell is a terminal pit paying -1, the same policy ends the
episode there, one cell short of the goal. Judged against the
model it was given, the policy really is optimal. A reward
the model forgets is a reward the policy never learns to
fear.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/policy-iteration/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
