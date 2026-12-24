"""Local Outlier Factor: how outlying a point is
compared with its own neighbours, not with everyone

A global distance rule asks how far a point sits from
the middle of all the data. That misses the point in
data with more than one density: a point at the edge
of a loose cluster can be further from its neighbours
than a point inside a tight cluster, without being
strange at all. Local Outlier Factor (Breunig and
coauthors, 2000) scores each point against its k
nearest neighbours only. For each point it works out
a local reachability density, roughly one over the
average distance at which its neighbours can be
reached, then divides the neighbours' densities by
the point's own. A point sitting like its neighbours
scores near 1. A point in a sparser patch than its
neighbours scores well above 1. The code below scores
a tight main cluster, one lone point far away, and
one tight little group far away. The lone point
scores high, as it should. The break is built into
the word local: the little group scores near 1 too,
because each member is surrounded by its partners at
the usual distance. LOF compares a point with its
neighbours, and a group that moves together brings
its own neighbourhood with it, so a coordinated
cluster far from everything else reads as normal
(numpy only).
Run: python algorithms/local-outlier-factor/impl.py
"""

import numpy as np


def local_outlier_factor(points, k=5):
    """Return the LOF score of every point.

    Steps, following the original paper. For each
    point, find its k nearest neighbours and its
    k-distance, the distance to the k-th neighbour.
    The reachability distance of a neighbour is the
    larger of that neighbour's own k-distance and the
    true distance, which smooths the score inside
    tight clusters. A point's local reachability
    density is one over its average reachability
    distance to its neighbours. Its LOF is the average
    of the neighbours' densities divided by its own:
    near 1 when it sits like them, above 1 when its
    patch is sparser than theirs.
    """
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or len(x) < 3:
        raise ValueError("points must be a 2D array with at least 3 rows")
    n = len(x)
    if not 1 <= int(k) < n:
        raise ValueError("k must be between 1 and n - 1")
    k = int(k)

    diff = x[:, None, :] - x[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dist, np.inf)
    order = np.argsort(dist, axis=1)
    neighbours = order[:, :k]
    neighbour_dist = np.take_along_axis(dist, neighbours, axis=1)
    k_distance = neighbour_dist[:, -1]

    reach = np.maximum(k_distance[neighbours], neighbour_dist)
    lrd = 1.0 / np.mean(reach, axis=1)
    lof = np.mean(lrd[neighbours], axis=1) / lrd
    return lof


def make_data():
    """Return the main cluster, the lone point, and the group.

    One generator with a fixed seed fills the parts in
    a fixed order, so every run sees the same numbers.
    The main cluster is 100 points from a normal blob
    at the origin with spread 0.5. The lone point sits
    at (8, 8), far from everything. The group is 8
    points from a normal blob at (6, -6) with spread
    0.3: just as far from the main cluster, but tight,
    so each member has close neighbours. Nothing is
    downloaded; every value is drawn here.
    """
    rng = np.random.default_rng(42)
    main = rng.normal(0.0, 0.5, size=(100, 2))
    lone = np.array([[8.0, 8.0]])
    group = rng.normal(0.0, 0.3, size=(8, 2)) + np.array([6.0, -6.0])
    return main, lone, group


if __name__ == "__main__":
    main, lone, group = make_data()
    points = np.vstack([main, lone, group])
    scores = local_outlier_factor(points, k=5)

    main_scores = scores[:100]
    lone_score = float(scores[100])
    group_scores = scores[101:]
    print("Synthetic data: 100 points in a tight blob at the origin,")
    print("one lone point at (8, 8), and a tight group of 8 at (6, -6)")
    print(f"main cluster LOF: mean {float(np.mean(main_scores)):.3f}, "
          f"max {float(np.max(main_scores)):.3f}")
    print(f"lone point LOF: {lone_score:.3f}")
    print("the lone point stands out, well above the near 1 of the blob")

    print(f"\ngroup LOF: mean {float(np.mean(group_scores)):.3f}, "
          f"max {float(np.max(group_scores)):.3f}")
    print("the group sits just as far away, but each member has")
    print("close partners, so LOF reads the whole group as normal:")
    print("a local score cannot see a group that moves together")
