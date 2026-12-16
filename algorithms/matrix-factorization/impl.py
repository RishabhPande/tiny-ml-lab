"""Matrix factorization: fill in a ratings matrix with a
low-rank product

Suppose 30 users have rated some of 20 items and most of the
grid is blank. Matrix factorization guesses that each user
and each item can be described by a short list of numbers, a
factor vector, and that a rating is roughly the dot product
of the two lists. Stack the user lists into U and the item
lists into V, and the whole grid of guesses is just U times
V transposed. The trick is learning the lists from the
ratings that do exist. This file uses alternating least
squares: hold the item lists fixed and every user list is a
small ridge regression on the items that user rated, then
hold the user lists fixed and solve the same way for the
items, and repeat. Each half step is exact, the observed
error falls sweep after sweep, and on the synthetic data
here the guesses for ratings nobody gave land close to the
true ones, because the true grid really was built from a
rank 3 product plus a little noise. The break is the user
who rated nothing. A user with no observed ratings gives
their regression no rows at all: the ridge system has only
the penalty term left, its right hand side is zero, and the
solved factor is exactly zero. Every prediction for that
user is then a dot product with a zero vector, the same 0
for every item, no matter how strongly the user would have
loved or hated each one. More sweeps cannot help and a
better solver cannot help, because there is no data to
solve from. That is the cold start problem, and it is a
hole in the data, not a bug in the code (numpy only).
Run: python algorithms/matrix-factorization/impl.py
"""

import numpy as np


def make_data(n_users=30, n_items=20, rank=3, seed=0,
              obs_frac=0.85, cold_user=0):
    """Return (ratings, mask, true_U, true_V) made synthetically.

    True factors are plain normal, the true ratings are their
    product plus noise with scale 0.05, and the mask marks
    about 85 percent of the entries as observed. One user,
    cold_user, has every entry hidden, so the data holds no
    trace of what that user likes.
    """
    rng = np.random.default_rng(int(seed))
    true_U = rng.normal(size=(int(n_users), int(rank)))
    true_V = rng.normal(size=(int(n_items), int(rank)))
    ratings = true_U @ true_V.T
    ratings = ratings + rng.normal(scale=0.05, size=ratings.shape)
    mask = rng.random(size=ratings.shape) < float(obs_frac)
    mask[int(cold_user), :] = False
    return ratings, mask, true_U, true_V


def _validate(ratings, mask, rank, reg, sweeps):
    ratings = np.asarray(ratings, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if ratings.ndim != 2 or ratings.size == 0:
        raise ValueError("ratings must be a non-empty 2D array")
    if mask.shape != ratings.shape:
        raise ValueError("mask must match the shape of ratings")
    if not np.all(np.isfinite(ratings)):
        raise ValueError("ratings must be finite")
    if int(rank) <= 0:
        raise ValueError("rank must be positive")
    if not np.isfinite(float(reg)) or float(reg) <= 0.0:
        raise ValueError("reg must be positive and finite")
    if int(sweeps) <= 0:
        raise ValueError("sweeps must be positive")
    return ratings, mask, int(rank), float(reg), int(sweeps)


def factorize(ratings, mask, rank=3, reg=0.1, sweeps=25, seed=1):
    """Learn user and item factors by alternating least squares.

    Returns (U, V, losses), where losses holds the mean
    squared error on the observed entries after every sweep.
    Each sweep solves every user factor as a ridge regression
    on the items that user rated, then every item factor the
    same way. A row or column with no observed entries solves
    to exactly zero: the penalty alone remains, against a
    right hand side of zero.
    """
    ratings, mask, rank, reg, sweeps = _validate(
        ratings, mask, rank, reg, sweeps)
    rng = np.random.default_rng(int(seed))
    U = rng.normal(scale=0.1, size=(ratings.shape[0], rank))
    V = rng.normal(scale=0.1, size=(ratings.shape[1], rank))
    eye = np.eye(rank)
    losses = []
    for _ in range(sweeps):
        for i in range(ratings.shape[0]):
            seen = mask[i]
            if np.any(seen):
                A = V[seen].T @ V[seen] + reg * eye
                U[i] = np.linalg.solve(A, V[seen].T @ ratings[i, seen])
            else:
                U[i] = np.zeros(rank)
        for j in range(ratings.shape[1]):
            seen = mask[:, j]
            if np.any(seen):
                A = U[seen].T @ U[seen] + reg * eye
                V[j] = np.linalg.solve(A, U[seen].T @ ratings[seen, j])
            else:
                V[j] = np.zeros(rank)
        errors = (U @ V.T - ratings)[mask]
        losses.append(float(np.mean(errors ** 2)))
    return U, V, np.array(losses)


def predict(U, V):
    """Return the full grid of predicted ratings, U times V.T."""
    U = np.asarray(U, dtype=float)
    V = np.asarray(V, dtype=float)
    return U @ V.T


if __name__ == "__main__":
    ratings, mask, _, _ = make_data()
    U, V, losses = factorize(ratings, mask)
    guesses = predict(U, V)

    warm_held = ~mask
    warm_held[0, :] = False
    warm_rmse = float(np.sqrt(np.mean(
        (guesses[warm_held] - ratings[warm_held]) ** 2)))
    print("Synthetic ratings: 30 users, 20 items, true rank 3")
    print(f"observed entries: {int(mask.sum())} of {mask.size}")
    print(f"observed RMSE, first sweep {np.sqrt(losses[0]):.4f}, "
          f"after 25 sweeps {np.sqrt(losses[-1]):.4f}")
    print(f"held-out RMSE for users with ratings: {warm_rmse:.4f}")
    print("the factors recover ratings nobody gave, as long as")
    print("the user rated something else")

    cold_rmse = float(np.sqrt(np.mean(
        (guesses[0] - ratings[0]) ** 2)))
    print("\nUser 0 rated nothing, the cold start case")
    print(f"learned factor for user 0: {np.round(U[0], 3).tolist()}")
    print(f"predictions for user 0 run from "
          f"{guesses[0].min():.3f} to {guesses[0].max():.3f}")
    print(f"held-out RMSE for user 0: {cold_rmse:.4f}")
    print("with no ratings the ridge solve has nothing on its")
    print("right hand side, the factor comes out exactly zero,")
    print("and every item gets the same prediction: 0")
