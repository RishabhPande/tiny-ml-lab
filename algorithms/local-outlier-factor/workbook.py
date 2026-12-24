"""Local Outlier Factor workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


def local_outlier_factor(points, k=5):
    """TODO: score every point against its k nearest neighbours.

    Steps: build the pairwise distance matrix and set the
    diagonal to infinity. Take each point's k nearest
    neighbours and its k-distance, the distance to the
    k-th neighbour. The reachability distance of a
    neighbour is the larger of that neighbour's own
    k-distance and the true distance. A point's local
    reachability density is one over its average
    reachability distance to its neighbours. Return the
    average of the neighbours' densities divided by each
    point's own density.
    """
    raise NotImplementedError("TODO: implement local_outlier_factor")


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
    rng = np.random.default_rng(42)
    main = rng.normal(0.0, 0.5, size=(100, 2))
    lone = np.array([[8.0, 8.0]])
    group = rng.normal(0.0, 0.3, size=(8, 2)) + np.array([6.0, -6.0])
    points = np.vstack([main, lone, group])
    holder = {}

    def _scores():
        holder["scores"] = local_outlier_factor(points, k=5)
        if holder["scores"].shape != (109,):
            raise AssertionError("one score per point")

    def _lone():
        if "scores" not in holder:
            raise NotImplementedError("TODO: implement the score first")
        if not float(holder["scores"][100]) > 20.0:
            raise AssertionError("the lone point should score well above 20")

    def _group():
        if "scores" not in holder:
            raise NotImplementedError("TODO: implement the score first")
        if not float(np.max(holder["scores"][101:])) < 1.2:
            raise AssertionError(
                "the tight far away group should still score near 1")

    results = [
        _check("scores come back one per point", _scores),
        _check("the lone point stands out", _lone),
        _check("the tight group reads as normal", _group),
    ]
    if all(results):
        print("Self-check OK. Now peek at impl.py and compare.")
    else:
        print("Keep going: fill the TODOs above and run again.")
