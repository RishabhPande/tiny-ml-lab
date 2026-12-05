# Day 45: Hamiltonian Monte Carlo

## Idea

Hamiltonian Monte Carlo samples from a distribution you can score and differentiate. The target here is a pair of standard Gaussians with correlation 0.8. Each step draws a fresh random momentum, then runs a short leapfrog simulation of a particle pulled along the gradient of the log density. Because the simulation nearly conserves total energy, the faraway point it reaches is accepted with high probability, so the chain takes long, directed trips instead of a random walk.

## Run

```bash
python algorithms/hamiltonian-monte-carlo/impl.py
pytest algorithms/hamiltonian-monte-carlo/test_hamiltonian_monte_carlo.py
```

## Break it

`test_breaks` sets the step size to 2.5. The leapfrog steps overshoot so far that the simulated energy is wildly wrong, the energy check rejects nearly every proposal, and the acceptance rate falls under 0.01 against the healthy run above 0.9. The chain repeats its starting point, so the sample variance is under 0.01 against the target 1 in both coordinates. A bigger step is not a faster sampler here, it is no sampler at all, and the acceptance rate is the dial that shows it.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/hamiltonian-monte-carlo/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
