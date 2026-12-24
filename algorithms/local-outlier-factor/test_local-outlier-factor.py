"""Tests for local-outlier-factor: a lone point far
from a tight blob scores 36.6 at k equal to 5, while a
tight group of 8 sitting just as far away scores 1.01
on average, because each member looks normal next to
its partners.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_local_outlier_factor",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
local_outlier_factor = _impl.local_outlier_factor
make_data = _impl.make_data


def test_works():
    """The lone point stands out and the blob sits near 1."""
    main, lone, group = make_data()
    points = np.vstack([main, lone, group])
    assert points.shape == (109, 2)

    scores = local_outlier_factor(points, k=5)
    main_scores = scores[:100]
    lone_score = float(scores[100])

    # The typical blob point sits like its neighbours:
    # median and mean both near 1.
    assert abs(float(np.median(main_scores)) - 1.0) < 0.1
    assert abs(float(np.mean(main_scores)) - 1.115) < 0.05

    # The lone point at (8, 8) is in a far sparser patch
    # than any of its neighbours, and it shows: 36.6 on
    # this fixed seed, dozens of times the blob median.
    assert abs(lone_score - 36.642) < 0.5
    assert lone_score > 20.0 * float(np.median(main_scores))

    # The score is a per point ratio, so it is positive
    # and finite everywhere, and a point scored against
    # a copy of a tight uniform grid stays near 1.
    assert np.all(np.isfinite(scores))
    assert np.all(scores > 0.0)
    grid = np.array([[x, y] for x in range(6) for y in range(6)],
                    dtype=float)
    grid_scores = local_outlier_factor(grid, k=5)
    assert abs(float(np.median(grid_scores)) - 1.0) < 0.35


def test_breaks():
    """A tight group far away reads as normal.

    The group is 8 points around (6, -6) with spread
    0.3, about as far from the blob as the lone point
    is. But LOF only ever compares a point with its k
    nearest neighbours, and at k equal to 5 every group
    member's neighbours are its partners, at the usual
    tight distance. So the group scores 1.009 on
    average, max 1.080, right in the blob's own range,
    while the lone point at the same kind of distance
    scores 36.6. A local score cannot see a group that
    moves together: the group brings its own
    neighbourhood with it.
    """
    main, lone, group = make_data()
    points = np.vstack([main, lone, group])

    # The group really is far away: every member sits
    # more than 6 units from the blob centre, like the
    # lone point, and far outside the blob's own spread.
    assert np.all(np.linalg.norm(group, axis=1) > 6.0)
    blob_radius = float(np.max(np.linalg.norm(main, axis=1)))
    assert np.all(np.linalg.norm(group, axis=1) > 2.0 * blob_radius)

    scores = local_outlier_factor(points, k=5)
    lone_score = float(scores[100])
    group_scores = scores[101:]

    # Far away, and still scored as ordinary points.
    assert abs(float(np.mean(group_scores)) - 1.009) < 0.05
    assert float(np.max(group_scores)) < 1.2
    assert float(np.max(group_scores)) < 0.05 * lone_score
