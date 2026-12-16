"""Matrix factorization workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


def make_data(n_users=30, n_items=20, rank=3, seed=0,
              obs_frac=0.85, cold_user=0):
    """Synthetic ratings with known true factors, one cold user."""
    rng = np.random.default_rng(int(seed))
    true_U = rng.normal(size=(int(n_users), int(rank)))
    true_V = rng.normal(size=(int(n_items), int(rank)))
    ratings = true_U @ true_V.T
    ratings = ratings + rng.normal(scale=0.05, size=ratings.shape)
    mask = rng.random(size=ratings.shape) < float(obs_frac)
    mask[int(cold_user), :] = False
    return ratings, mask, true_U, true_V


def factorize(ratings, mask, rank=3, reg=0.1, sweeps=25, seed=1):
    """TODO: start U and V as small normal draws from the seed.
    Each sweep, solve every user factor as a ridge regression
    on the items that user rated: the system is V transposed
    times V over the seen items, plus reg times the identity,
    against V transposed times the seen ratings. A user with
    no seen items gets a factor of zeros. Then solve every
    item factor the same way with the roles swapped. After
    each sweep, record the mean squared error on the observed
    entries. Return U, V, and the array of losses."""
    raise NotImplementedError("TODO: implement factorize")


def _check(name, fn):
    try:
        fn()
    except NotImplementedError:
        print(f"[TODO] {name} is not implemented yet")
        return False
    except Exception as exc:  # noqa: BLE001 - workbook feedback, not a test
        print(f"[ERROR] {name} raised {type(exc).__name__}: {exc}")
        return False
    print(f"[OK] {name} runs")
    return True


if __name__ == "__main__":
    holder = {}

    def _fit():
        ratings, mask, _, _ = make_data()
        holder["ratings"] = ratings
        holder["mask"] = mask
        holder["out"] = factorize(ratings, mask)

    def _values():
        if "out" not in holder:
            raise NotImplementedError(
                "TODO: implement factorize first")
        U, V, losses = holder["out"]
        ratings, mask = holder["ratings"], holder["mask"]
        guesses = U @ V.T
        held = ~mask
        held[0, :] = False
        rmse = float(np.sqrt(np.mean(
            (guesses[held] - ratings[held]) ** 2)))
        if not rmse < 0.15:
            raise AssertionError("held-out RMSE should be under 0.15")
        if not losses[-1] < 0.01:
            raise AssertionError("final observed loss should be under 0.01")

    results = [
        _check("factorize", _fit),
        _check("held-out ratings recovered", _values),
    ]
    if all(results):
        print("All parts implemented. Now run: "
              "pytest test_matrix-factorization.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
