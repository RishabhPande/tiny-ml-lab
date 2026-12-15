# Day 56: Gradient Descent

## Idea

Gradient descent fits a model by walking downhill on its
loss. Start from a guess, work out which way the loss slopes
at that guess, the gradient, and step the other way by a
fixed amount, the learning rate. For a linear model on mean
squared error the gradient is the errors weighted by the
features. At a learning rate of 0.1 every step lands lower
than the last on the demo data, and after 500 steps the
weights sit close to the true 2, -3 and 1.5 that made it.

## Run

```bash
python algorithms/gradient-descent/impl.py
pytest algorithms/gradient-descent/test_gradient-descent.py
```

## Break it

`test_breaks` runs the same code on the same data with a
learning rate of 1.5. Each step overshoots the bottom of the
loss bowl and lands higher up the far wall, the gradient
there is bigger and points back, and the next step
overshoots by more. After only 30 steps the loss is many
orders of magnitude above where it started and the weights
are nowhere near the true ones. At 0.1 the same code reaches
the answer, so the failure is the step size, not the
gradient.

## Workbook

Fork the repo, fill in [workbook.py](workbook.py), and check yourself:

```bash
python algorithms/gradient-descent/workbook.py
```

Peek at [impl.py](impl.py) only if you get stuck.
