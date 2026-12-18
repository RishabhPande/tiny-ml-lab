"""Locality-sensitive hashing: bucket near-duplicates with
random hyperplanes

Brute force nearest neighbor search compares a query with
every point in the set. That is fine for hundreds of points
and hopeless for millions. Locality-sensitive hashing, LSH
for short, trades a little accuracy for a lot of speed: hash
each point so that similar points are likely to land in the
same bucket, then only compare the query with the points
that share one of its buckets. This file uses the classic
random hyperplane scheme for cosine similarity. Each table
draws a handful of random planes through the origin. A point
is hashed by the sign of its dot product with every plane,
one bit per plane, so each table sorts points into buckets
by a short bit string. Two points with a small angle between
them disagree on a given bit with probability equal to that
angle divided by pi, so close points usually agree on every
bit and share a bucket, while far points almost never do.
One table still misses pairs that happen to straddle a single
plane, so the index builds several tables with fresh planes
and a query gathers candidates from all of them, then ranks
just those candidates by exact cosine similarity. On the
synthetic clusters here that recovers the true nearest
neighbor for nearly every query while comparing the query
with a small slice of the data. The break is greed: pack too
many bits into a single table and every extra bit is one more
chance for a close pair to disagree. With 20 bits and one
table, a neighbor at cosine above 0.9 shares the bucket with
probability of a few percent, most buckets hold a single
point, most queries find no candidate at all, and the true
neighbor sits in a bucket of its own, invisible to the
search. The hash did exactly what it was told to do. The
table was just asked to be far too specific (numpy only).
Run: python algorithms/locality-sensitive-hashing/impl.py
"""

import numpy as np


def make_data(n_clusters=6, per_cluster=40, dim=16, seed=0,
              noise=0.25):
    """Return (X, labels) of unit vectors in tight clusters.

    Cluster centers are random unit vectors. Each point is
    its center plus Gaussian noise of the given scale, then
    normalized back to unit length, so cosine similarity is
    just the dot product and points from one cluster sit at
    cosine roughly 0.9 from each other.
    """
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


def _validate(X, n_bits, n_tables):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.size == 0:
        raise ValueError("X must be a non-empty 2D array")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must be finite")
    if int(n_bits) <= 0:
        raise ValueError("n_bits must be positive")
    if int(n_tables) <= 0:
        raise ValueError("n_tables must be positive")
    return X, int(n_bits), int(n_tables)


def _keys(X, planes):
    """Return the bucket key of every row of X for one table.

    planes has shape (n_bits, dim) and the key packs the sign
    of each dot product into a tuple of booleans.
    """
    signs = (X @ planes.T) >= 0
    return [tuple(row) for row in signs]


def build_index(X, n_bits=5, n_tables=8, seed=1):
    """Build an LSH index and return (planes, tables).

    planes has shape (n_tables, n_bits, dim). tables is a
    list with one dict per table, mapping each bucket key to
    the list of point indices that hashed to it.
    """
    X, n_bits, n_tables = _validate(X, n_bits, n_tables)
    rng = np.random.default_rng(int(seed))
    planes = rng.normal(size=(n_tables, n_bits, X.shape[1]))
    tables = []
    for t in range(n_tables):
        buckets = {}
        for i, key in enumerate(_keys(X, planes[t])):
            buckets.setdefault(key, []).append(i)
        tables.append(buckets)
    return planes, tables


def candidate_set(planes, tables, query):
    """Return the sorted indices that share a bucket with query.

    The query is hashed under every table and the union of
    the matching buckets comes back. Points in no matching
    bucket are never compared with the query at all.
    """
    query = np.asarray(query, dtype=float)
    found = set()
    for t, buckets in enumerate(tables):
        key = tuple((query @ planes[t].T) >= 0)
        found.update(buckets.get(key, []))
    return sorted(found)


def _unit_rows(rows):
    """Normalize rows without squaring very large or small values."""
    scale = np.max(np.abs(rows), axis=-1, keepdims=True)
    scaled = rows / np.where(scale == 0, 1.0, scale)
    norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(norm == 0, 1.0, norm)


def _cosine_scores(rows, query):
    # A zero vector has no direction; use score zero for it in this demo.
    return _unit_rows(rows) @ _unit_rows(query)


def search(X, planes, tables, query, k=1):
    """Return the indices of the k best candidates by cosine.

    Only the candidate set is ranked, by exact cosine
    similarity with the query, best first. The list is
    shorter than k when the candidate set itself is smaller,
    and empty when no bucket matched at all.
    """
    X = np.asarray(X, dtype=float)
    query = np.asarray(query, dtype=float)
    cands = candidate_set(planes, tables, query)
    if not cands:
        return []
    sims = _cosine_scores(X[cands], query)
    order = np.argsort(-sims, kind="stable")
    return [cands[i] for i in order[:int(k)]]


def brute_force_top1(X, query, exclude=None):
    """Return the index of the exact nearest neighbor of query.

    Cosine similarity over every row of X, with one index
    optionally excluded, so a point never matches itself.
    """
    X = np.asarray(X, dtype=float)
    query = np.asarray(query, dtype=float)
    sims = _cosine_scores(X, query)
    if exclude is not None:
        sims = sims.copy()
        sims[int(exclude)] = -np.inf
    return int(np.argmax(sims))


def recall_at_1(X, planes, tables):
    """Return (recall, empty_fraction) over all points as queries.

    Each point queries the index for its single best match,
    itself excluded from the candidates. recall is the share
    of queries where that match is the true nearest neighbor,
    and empty_fraction is the share that found no other point
    in any of their buckets.
    """
    hits = 0
    empty = 0
    for i in range(X.shape[0]):
        found = search(X, planes, tables, X[i], k=5)
        found = [j for j in found if j != i]
        if not found:
            empty += 1
            continue
        if found[0] == brute_force_top1(X, X[i], exclude=i):
            hits += 1
    n = float(X.shape[0])
    return hits / n, empty / n


if __name__ == "__main__":
    X, labels = make_data()
    planes, tables = build_index(X)
    recall, empty = recall_at_1(X, planes, tables)

    sizes = [len(candidate_set(planes, tables, X[i]))
             for i in range(X.shape[0])]
    print("Synthetic data: 240 unit vectors, 6 clusters, dim 16")
    print("index: 8 tables of 5 random hyperplanes each")
    print(f"mean candidates per query: {float(np.mean(sizes)):.1f} "
          f"of {X.shape[0]} points")
    print(f"recall of the true nearest neighbor: {recall:.3f}")
    print(f"queries with no candidate at all: {empty:.3f}")
    print("a handful of bits per table, repeated over several")
    print("tables, finds the true neighbor while skipping most")
    print("of the data")

    planes, tables = build_index(X, n_bits=20, n_tables=1, seed=1)
    recall, empty = recall_at_1(X, planes, tables)
    print("\nOne table of 20 hyperplanes, the greedy version")
    print(f"recall of the true nearest neighbor: {recall:.3f}")
    print(f"queries with no candidate at all: {empty:.3f}")
    print("every extra bit is one more plane a close pair can")
    print("straddle, so the buckets shatter, most queries find")
    print("nobody to compare with, and the true neighbor sits")
    print("alone in a bucket the query never opens")
