# Day 41: Genetic Algorithm

## Idea

A genetic algorithm evolves a population of bit strings
toward a target pattern. Each string scores by how many
bits match the target. Parents are picked by tournament,
two parents swap tails at a random cut point to make a
child, and each bit of the child flips with a small
probability. The fittest few are copied over unchanged,
so a good find is never lost, and generation by
generation the population climbs from random strings,
where about half the bits match, to the target itself.

## Run

```bash
python algorithms/genetic-algorithm/impl.py
pytest algorithms/genetic-algorithm/test_genetic_algorithm.py
```

## Break it

`test_breaks` turns the mutation rate up to 0.5. At that
rate each bit of a child flips as often as not, so the
child carries almost no information about its parents
and selection has nothing stable to build on. After the
same 100 generations the best string still matches fewer
than 33 of the 40 bits, about what the best of 100 fresh
coin tosses reaches, while a mutation rate of 0.01
reaches at least 39. Mutation is the only source of new
bit values, but too much of it destroys the inheritance
selection depends on.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/genetic-algorithm/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
