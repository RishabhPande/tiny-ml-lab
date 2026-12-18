"""Tests for locality-sensitive-hashing: a few bits per table
over several tables recovers the true nearest neighbor for
nearly every query, but one table with too many bits shatters
the buckets and most queries find no candidate at all.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_locality_sensitive_hashing",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
build_index = _impl.build_index
candidate_set = _impl.candidate_set
make_data = _impl.make_data
recall_at_1 = _impl.recall_at_1
search = _impl.search


def test_works():
    """LSH finds the true neighbor while checking few points."""
    X, labels = make_data()
    planes, tables = build_index(X)
    recall, empty = recall_at_1(X, planes, tables)

    # Nearly every query gets its true nearest neighbor back
    # as the top hit, and no query comes back empty handed.
    assert recall > 0.9
    assert empty == 0.0

    # The point of the index: the candidate set is a small
    # slice of the data, not the whole set scanned by brute
    # force.
    sizes = [len(candidate_set(planes, tables, X[i]))
             for i in range(X.shape[0])]
    assert float(np.mean(sizes)) < 0.5 * X.shape[0]

    # A query sitting on a cluster center is matched with a
    # point from that same cluster.
    top = search(X, planes, tables, X[0], k=5)
    top = [j for j in top if j != 0]
    assert labels[top[0]] == labels[0]


def test_breaks():
    """Twenty bits in one table shatter the buckets.

    A close pair disagrees on one bit with probability equal
    to its angle over pi, so 20 bits in a single table leave
    a neighbor at cosine above 0.9 with a chance of only a few percent of
    sharing the bucket. Most queries find no other point in
    any bucket, and recall collapses next to the sane index.
    """
    X, _ = make_data()
    planes, tables = build_index(X, n_bits=20, n_tables=1, seed=1)
    recall, empty = recall_at_1(X, planes, tables)

    good_planes, good_tables = build_index(X)
    good_recall, _ = recall_at_1(X, good_planes, good_tables)

    # Most queries open their buckets and find nobody there.
    assert empty > 0.5
    # And the true neighbor is almost never recovered.
    assert recall < 0.2
    assert recall < good_recall - 0.5


def test_cosine_ranking_is_independent_of_vector_length():
    """A long off-axis vector must not outrank a shorter exact match."""
    points = np.array([[10.0, 10.0], [1.0, 0.0], [4.0, 0.0]])
    query = np.array([2.0, 0.0])
    # Put all three points in the query's bucket, so this tests ranking,
    # not the chance of a collision with randomly chosen planes.
    planes = np.array([[[1.0, 0.0]]])
    tables = [{(True,): [0, 1, 2]}]
    assert search(points, planes, tables, query, k=3) == [1, 2, 0]
    assert _impl.brute_force_top1(points, query) == 1
    assert _impl.brute_force_top1(points, query, exclude=1) == 2

    # Cosine rankings also hold when representable finite magnitudes
    # would overflow or underflow an unscaled sum of squares.
    scaled = points * np.array([1e150, 1e-200, 1e200])[:, None]
    assert search(scaled, planes, tables, query, k=3) == [1, 2, 0]
    assert _impl.brute_force_top1(scaled, query) == 1
