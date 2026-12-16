"""Tests for matrix-factorization: alternating least squares
recovers held-out ratings for users who rated other items,
but a user who rated nothing gets a factor of exactly zero
and the same prediction, 0, for every item.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_matrix_factorization",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
factorize = _impl.factorize
make_data = _impl.make_data
predict = _impl.predict


def test_works():
    """Factorization recovers ratings that were held out."""
    ratings, mask, _, _ = make_data()
    U, V, losses = factorize(ratings, mask)
    guesses = predict(U, V)

    # The observed error falls sweep after sweep to about
    # the noise level, 0.05 squared.
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.01

    # Held-out entries for users who rated other items land
    # close to the true ratings: the low-rank guess fills in
    # blanks it never saw.
    held = ~mask
    held[0, :] = False
    rmse = float(np.sqrt(np.mean((guesses[held] - ratings[held]) ** 2)))
    assert rmse < 0.15

    # The recovered grid tracks the full true grid for the
    # warm users, not just the entries it trained on.
    full = float(np.sqrt(np.mean((guesses[1:] - ratings[1:]) ** 2)))
    assert full < 0.15


def test_breaks():
    """A user with no ratings gets zero for every item.

    User 0 has every entry hidden. Their ridge regression
    has no rows, so the penalty term stands alone against a
    right hand side of zero and the factor solves to exactly
    zero. Every prediction for that user is a dot product
    with a zero vector, the same 0 for a loved item and a
    hated one alike, and the error is many times the error
    for warm users. The same code fills in held-out ratings
    well for everyone else, so the failure is the missing
    data, not the solver.
    """
    ratings, mask, _, _ = make_data()
    U, V, _ = factorize(ratings, mask)
    guesses = predict(U, V)

    assert np.array_equal(U[0], np.zeros(3))
    assert np.all(guesses[0] == 0.0)

    cold_rmse = float(np.sqrt(np.mean((guesses[0] - ratings[0]) ** 2)))
    held = ~mask
    held[0, :] = False
    warm_rmse = float(np.sqrt(np.mean(
        (guesses[held] - ratings[held]) ** 2)))
    assert cold_rmse > 0.4
    assert cold_rmse > 5.0 * warm_rmse


def test_a_few_ratings_rescue_the_cold_user():
    """The same user stops being cold once some ratings exist."""
    ratings, mask, _, _ = make_data()
    rng = np.random.default_rng(3)
    rescued = mask.copy()
    rescued[0, rng.choice(ratings.shape[1], size=6,
                          replace=False)] = True
    U, V, _ = factorize(ratings, rescued)
    guesses = predict(U, V)

    assert not np.array_equal(U[0], np.zeros(3))
    still_held = ~rescued
    rmse = float(np.sqrt(np.mean(
        (guesses[0][still_held[0]] - ratings[0][still_held[0]]) ** 2)))
    assert rmse < 0.25


def test_reproducible_and_validated():
    """Same data, same result, and bad inputs are refused."""
    ratings, mask, _, _ = make_data()
    first = factorize(ratings, mask, sweeps=5)
    second = factorize(ratings, mask, sweeps=5)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert len(first[2]) == 5

    for bad in (
        lambda: factorize(ratings, mask, rank=0),
        lambda: factorize(ratings, mask, reg=0.0),
        lambda: factorize(ratings, mask, reg=-0.1),
        lambda: factorize(ratings, mask, sweeps=0),
        lambda: factorize(ratings, mask[:-1]),
        lambda: factorize(ratings.ravel(), mask),
        lambda: factorize([[float("nan"), 1.0]] * 4,
                          [[True, True]] * 4),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
