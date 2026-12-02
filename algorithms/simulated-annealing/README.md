# Day 42: Simulated Annealing

## Idea

Simulated annealing searches a bumpy landscape by
sometimes accepting a worse point, less and less often
as the temperature cools. The landscape here is the
one-dimensional Rastrigin function, which has one
global minimum at 0 and a local minimum near every
whole number. A proposed step is always accepted when
it goes downhill, and accepted with probability
exp(-delta / T) when it goes uphill. Early on, while T
is high, the search can climb out of a local trap and
wander; as T falls geometrically the steps turn almost
all downhill and the search settles into the best basin
it found.

## Run

```bash
python algorithms/simulated-annealing/impl.py
pytest algorithms/simulated-annealing/test_simulated_annealing.py
```

## Break it

`test_breaks` holds the temperature at 0. No uphill step
is ever accepted, so the search is plain greedy descent:
from a start at 1.8 it slides into the local minimum
near x = 2 and stays, ending with energy above 3, while
the annealed run from the same start, with the same step
size, gets below 0.5 and lands within 0.25 of the global
minimum at 0. The heat is not a nicety; on a landscape
with traps, it is the only way out of the first basin a
search falls into.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/simulated-annealing/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
