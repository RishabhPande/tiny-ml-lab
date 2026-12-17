"""Locality-sensitive hashing workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

import numpy as np


def make_data(n_clusters=6, per_cluster=40, dim=16, seed=0,
              noise=0.25):
    """Synthetic unit vectors in tight clusters."""
    rng = np.random.default_rng(int(seed))
    centers = rng.normal(size=(int(n_clusters), int(dim)))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    blocks = []
    labels = []
    for c in range(int(n_clusters)):
        pts = centers[c] + float(noise) * rng.normal(
            size=(int(per_cluster), int(dim)))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        blocks.append(pts)
        labels.extend([c] * int(per_cluster))
    return np.vstack(blocks), np.array(labels)


def build_index(X, n_bits=5, n_tables=8, seed=1):
    """TODO: draw planes of shape (n_tables, n_bits, dim) from
    the seed. For each table, hash every point by the tuple of
    signs of its dot products with that table's planes, and
    collect a dict from each key to the list of point indices
    that produced it. Return the planes and the list of dicts."""
    raise NotImplementedError("TODO: implement build_index")


def candidate_set(planes, tables, query):
    """TODO: hash the query under every table the same way
    build_index hashed the points, gather the indices stored
    under each matching key, and return them as one sorted
    list with no duplicates."""
    raise NotImplementedError("TODO: implement candidate_set")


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

    def _build():
        X, labels = make_data()
        holder["X"] = X
        holder["labels"] = labels
        holder["index"] = build_index(X)

    def _recall():
        if "index" not in holder:
            raise NotImplementedError(
                "TODO: implement build_index first")
        X, labels = holder["X"], holder["labels"]
        planes, tables = holder["index"]
        hits = 0
        for i in range(X.shape[0]):
            cands = [j for j in candidate_set(planes, tables, X[i])
                     if j != i]
            if not cands:
                continue
            sims = X[cands] @ X[i]
            best = cands[int(np.argmax(sims))]
            truth = int(np.argmax(
                np.where(np.arange(X.shape[0]) == i, -np.inf,
                         X @ X[i])))
            if best == truth:
                hits += 1
        recall = hits / X.shape[0]
        if not recall > 0.9:
            raise AssertionError("recall should be above 0.9")

    results = [
        _check("build_index", _build),
        _check("nearest neighbor recall", _recall),
    ]
    if all(results):
        print("All parts implemented. Now run: "
              "pytest test_locality-sensitive-hashing.py")
    else:
        print("Still TODO: fill in the parts above, then run this file again.")
