"""Tests for minhash: a signature with 256 hashes reads
the similarity of two 1000 item sets to well under a
point, and identical sets read back as exactly one, but
a signature with 4 hashes reads a barely overlapping
pair as near five times more similar than it is.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_minhash",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
MinHash = _impl.MinHash
make_sets = _impl.make_sets
true_jaccard = _impl.true_jaccard


def _sketch(items, num_perm):
    sketch = MinHash(num_perm=num_perm)
    sketch.add_all(items)
    return sketch


def test_works():
    """A 256 hash signature tracks the true similarity."""
    a, b = make_sets()

    # The sets really are the sets described: 1000 items
    # each, 500 shared, 1500 in the union, similarity a
    # third, checked exactly with plain sets.
    assert len(a) == 1000
    assert len(b) == 1000
    assert len(set(a) & set(b)) == 500
    assert len(set(a) | set(b)) == 1500
    assert abs(true_jaccard(a, b) - 1.0 / 3.0) < 1e-12

    sketch_a = _sketch(a, 256)
    sketch_b = _sketch(b, 256)
    assert sketch_a.signature.shape == (256,)

    # The estimate lands within two points of the truth.
    # The standard error at 256 hashes is about three
    # points, and this fixed pair of sets lands closer.
    est = sketch_a.jaccard(sketch_b)
    assert abs(est - 1.0 / 3.0) < 0.02

    # Identical sets agree on every entry, exactly: the
    # same items give the same minima under every hash.
    same = _sketch(a, 256)
    assert sketch_a.jaccard(same) == 1.0

    # Disjoint sets share no item, so no minimum can come
    # from a shared item, and the estimate is exactly zero.
    apart = _sketch(range(2000, 3000), 256)
    assert sketch_a.jaccard(apart) == 0.0

    # Adding the same items again changes nothing at all:
    # each minimum is already at or below every repeat.
    before = sketch_a.signature.copy()
    sketch_a.add_all(a)
    assert np.array_equal(sketch_a.signature, before)


def test_breaks():
    """A 4 hash signature reads a faint overlap as 0.25.

    Four entries can only give an estimate that is a
    multiple of a quarter, and each entry is one coin flip
    whose weight is the true similarity. On two sets that
    share 100 items out of a union of 1900, a similarity
    of about 0.053, one of the four minima happens to land
    in the overlap, so the tiny signature reports 0.25,
    near five times the truth. The 256 hash signature on
    the same sets reads 0.047, within a point. Nothing in
    the sketch warns about this: it returns a plain number
    either way, and only the signature length says how
    much that number can be trusted.
    """
    a = list(range(1000))
    b = list(range(900, 1900))
    truth = true_jaccard(a, b)
    assert abs(truth - 100.0 / 1900.0) < 1e-12
    assert truth < 0.06

    tiny_est = _sketch(a, 4).jaccard(_sketch(b, 4))
    good_est = _sketch(a, 256).jaccard(_sketch(b, 256))

    # The roomy sketch is close, the tiny one is not close
    # at all: its error is more than ten times larger.
    good_err = abs(good_est - truth)
    tiny_err = abs(tiny_est - truth)
    assert good_err < 0.02
    assert tiny_err > 0.15
    assert tiny_err > 10 * good_err

    # And the tiny estimate is near five times the truth,
    # a similarity an exact set comparison gets trivially
    # right.
    assert tiny_est == 0.25
    assert tiny_est > 4 * truth
    assert good_est < 0.06


def test_sketches_with_different_seeds_are_rejected():
    # Identical sets hashed differently used to read as 0.0 similar.
    a, b = MinHash(seed=1), MinHash(seed=2)
    a.add_all(range(100))
    b.add_all(range(100))
    try:
        a.jaccard(b)
    except ValueError as err:
        assert "seed" in str(err)
    else:
        raise AssertionError("different seeds must not be compared")
