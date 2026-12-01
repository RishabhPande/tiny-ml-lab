"""Genetic algorithm: evolve a population of bit strings
toward a target by selection, crossover and mutation.

Each individual is a row of bits, and its fitness is how
many bits match a fixed target pattern. Every generation,
parents are picked by tournament: draw a few individuals
at random and keep the fittest of the draw. Two parents
swap tails at a random cut point to make a child, then
each bit of the child flips with a small probability.
The best few individuals are copied over unchanged, so a
good find is never lost. Bit by bit the population climbs
from random strings, where about half the bits match, to
the target itself. The catch is the mutation rate: it is
the only source of new bit values, but at a rate of one
half every child is a coin toss no matter who its parents
were, so selection has nothing stable to hold on to and
the best fitness stays down at the level a random draw
would reach (numpy only).
Run: python algorithms/genetic-algorithm/impl.py
"""

import numpy as np


def make_target(n_bits=40, seed=0):
    """A fixed target bit pattern of length n_bits.

    The pattern is drawn once from the seed, so a run is
    scored against the same target every time. Returns a
    (n_bits,) array of 0s and 1s.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n_bits)


def fitness_of(population, target):
    """Matching-bit count of each row against the target.

    population is an (n, n_bits) array and target a
    (n_bits,) array. Returns an (n,) array of counts,
    from 0 to n_bits.
    """
    pop = np.asarray(population)
    tgt = np.asarray(target)
    return np.sum(pop == tgt, axis=1)


class GeneticAlgorithm:
    """Genetic algorithm over bit strings with a fixed target.

    Tournament selection picks each parent as the fittest
    of tournament_size random draws. With probability
    crossover_rate two parents swap tails at one random
    cut point, otherwise the first parent is copied. Each
    bit then flips with probability mutation_rate, and the
    elite_count fittest individuals of the old population
    are carried over unchanged. All random draws use seed,
    so runs repeat.
    """

    def __init__(self, n_bits=40, pop_size=100, mutation_rate=0.01,
                 crossover_rate=0.9, tournament_size=3, elite_count=2,
                 seed=0):
        if n_bits < 2:
            raise ValueError("n_bits must be at least 2")
        if pop_size < 2:
            raise ValueError("pop_size must be at least 2")
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be between 0 and 1")
        if tournament_size < 1:
            raise ValueError("tournament_size must be at least 1")
        if elite_count < 0 or elite_count >= pop_size:
            raise ValueError("elite_count must be in [0, pop_size)")
        self.n_bits = int(n_bits)
        self.pop_size = int(pop_size)
        self.mutation_rate = float(mutation_rate)
        self.crossover_rate = float(crossover_rate)
        self.tournament_size = int(tournament_size)
        self.elite_count = int(elite_count)
        self.seed = int(seed)

    def _tournament(self, rng, fitness):
        draws = rng.integers(0, self.pop_size, size=self.tournament_size)
        return draws[np.argmax(fitness[draws])]

    def run(self, target, n_generations=100):
        """Evolve for n_generations against the target pattern.

        Returns the best individual found as a (n_bits,)
        array, and stores it in self.best_, its fitness in
        self.best_fitness_, the best fitness of each
        generation in self.history_, and the final
        population in self.population_.
        """
        tgt = np.asarray(target)
        if tgt.shape != (self.n_bits,):
            raise ValueError("target must have shape (n_bits,)")
        rng = np.random.default_rng(self.seed)
        population = rng.integers(0, 2, size=(self.pop_size, self.n_bits))
        history = []
        for _ in range(n_generations):
            fitness = fitness_of(population, tgt)
            history.append(int(fitness.max()))
            order = np.argsort(-fitness)
            next_population = []
            for elite in order[:self.elite_count]:
                next_population.append(population[elite].copy())
            while len(next_population) < self.pop_size:
                parent_a = population[self._tournament(rng, fitness)]
                parent_b = population[self._tournament(rng, fitness)]
                if rng.random() < self.crossover_rate:
                    cut = int(rng.integers(1, self.n_bits))
                    child = np.concatenate([parent_a[:cut], parent_b[cut:]])
                else:
                    child = parent_a.copy()
                flips = rng.random(self.n_bits) < self.mutation_rate
                child = np.where(flips, 1 - child, child)
                next_population.append(child)
            population = np.array(next_population)
        fitness = fitness_of(population, tgt)
        history.append(int(fitness.max()))
        best = int(np.argmax(fitness))
        self.population_ = population
        self.best_ = population[best].copy()
        self.best_fitness_ = int(fitness[best])
        self.history_ = history
        return self.best_


if __name__ == "__main__":
    target = make_target(n_bits=40, seed=7)
    rng = np.random.default_rng(1)
    start = rng.integers(0, 2, size=(100, 40))
    start_best = int(fitness_of(start, target).max())
    print("Genetic algorithm on a 40-bit target pattern (target seed 7, run seed 0)")
    print(f"best of a random starting population: {start_best} of 40 bits")

    ga = GeneticAlgorithm(seed=0)
    best = ga.run(target, n_generations=100)
    print(f"best after 100 generations:           {ga.best_fitness_} of 40 bits")
    print(f"generations to first reach 38:        "
          f"{next(i for i, f in enumerate(ga.history_) if f >= 38)}")
    print("selection, crossover and a little mutation climb to the target")

    print("\nSame run with the mutation rate turned up to 0.5")
    wild = GeneticAlgorithm(mutation_rate=0.5, seed=0)
    wild.run(target, n_generations=100)
    print(f"best after 100 generations:           {wild.best_fitness_} of 40 bits")
    print("at that rate every child is a fresh coin toss,")
    print("so selection keeps nothing and the score stays near chance")
