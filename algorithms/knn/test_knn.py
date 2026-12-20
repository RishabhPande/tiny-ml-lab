"""Tests for kNN: it aces clean blobs, and noisy dimensions sink it."""

import os
import sys

import numpy as np
import pytest

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_knn", os.path.join(os.path.dirname(__file__), "impl.py")
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
KNNClassifier, accuracy = _impl.KNNClassifier, _impl.accuracy


def _blobs(rng, n_per_class, n_noise=0, noise_scale=3.0):
    """Two blobs separated on the first two features, plus noise features."""
    base_train = np.vstack(
        [rng.normal(0, 1, (n_per_class, 2)), rng.normal(0, 1, (n_per_class, 2)) + [4, 0]]
    )
    base_test = np.vstack(
        [rng.normal(0, 1, (n_per_class // 2, 2)), rng.normal(0, 1, (n_per_class // 2, 2)) + [4, 0]]
    )
    y_train = np.array([0] * n_per_class + [1] * n_per_class)
    y_test = np.array([0] * (n_per_class // 2) + [1] * (n_per_class // 2))
    if n_noise:
        noise_train = rng.uniform(-noise_scale, noise_scale, (2 * n_per_class, n_noise))
        noise_test = rng.uniform(-noise_scale, noise_scale, (n_per_class, n_noise))
        return (
            np.hstack([base_train, noise_train]),
            y_train,
            np.hstack([base_test, noise_test]),
            y_test,
        )
    return base_train, y_train, base_test, y_test


def test_works():
    """On clean 2D blobs, kNN is nearly perfect."""
    rng = np.random.default_rng(0)
    X_train, y_train, X_test, y_test = _blobs(rng, 200)
    knn = KNNClassifier(n_neighbors=5).fit(X_train, y_train)
    assert accuracy(y_test, knn.predict(X_test)) > 0.95


def test_breaks():
    """With 50 noisy features, distance stops meaning anything."""
    rng = np.random.default_rng(0)
    X_train, y_train, X_test, y_test = _blobs(rng, 200)
    clean = KNNClassifier(n_neighbors=5).fit(X_train, y_train)
    clean_acc = accuracy(y_test, clean.predict(X_test))
    X_train_n, y_train_n, X_test_n, y_test_n = _blobs(rng, 200, n_noise=50)
    noisy = KNNClassifier(n_neighbors=5).fit(X_train_n, y_train_n)
    noisy_acc = accuracy(y_test_n, noisy.predict(X_test_n))
    assert noisy_acc < clean_acc - 0.15


# Boundary regressions: all training rows are a valid neighbor set.

@pytest.mark.parametrize("labels,expected", [([7], 7), ([2, 1, 2], 2),
                                            ([2, 1], 1), (["z", "a"], "a")])
def test_all_training_rows_can_vote(labels, expected):
    X = np.arange(len(labels), dtype=float).reshape(-1, 1)
    model = KNNClassifier(n_neighbors=len(labels)).fit(X, labels)
    assert model.predict([[0.0], [99.0]]).tolist() == [expected, expected]


@pytest.mark.parametrize("k", [0, -1, 4, 1.5, "2", True, False,
                              np.bool_(True), np.nan, np.inf])
def test_invalid_neighbor_counts_have_clear_error(k):
    model = KNNClassifier(n_neighbors=k).fit([[0.0], [1.0], [2.0]], [0, 1, 1])
    with pytest.raises(ValueError, match="n_neighbors must be an integer between 1"):
        model.predict([[0.5]])


def test_numpy_integer_neighbor_count_is_valid():
    model = KNNClassifier(n_neighbors=np.int64(3)).fit([[0.0], [1.0], [2.0]], [0, 1, 1])
    assert model.predict([[0.5]]).tolist() == [1]


def test_empty_training_set_has_no_valid_neighbor_count():
    model = KNNClassifier(n_neighbors=1).fit(np.empty((0, 1)), [])
    with pytest.raises(ValueError, match="n_neighbors must be an integer between 1"):
        model.predict([[0.5]])


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_neighbors_match_full_sort_without_distance_ties(k):
    X = np.array([[0.0], [2.0], [5.0], [9.0], [14.0]])
    y = np.array(["b", "a", "b", "c", "a"])
    queries = np.array([[0.3], [6.2], [19.7]])
    expected = []
    for query in queries:
        nearest = np.argsort(np.linalg.norm(X - query, axis=1))[:k]
        labels, counts = np.unique(y[nearest], return_counts=True)
        expected.append(labels[np.argmax(counts)])
    model = KNNClassifier(n_neighbors=k).fit(X, y)
    assert model.predict(queries).tolist() == expected


def test_memory_blocking_preserves_neighbor_votes(monkeypatch):
    rng = np.random.default_rng(34)
    train = rng.integers(-3, 4, size=(40, 6)).astype(float)
    train[1] = train[0]
    labels = rng.choice(["a", "b", "c"], size=len(train))
    queries = np.vstack([train[:1], rng.integers(-3, 4, size=(16, train.shape[1]))])
    # Reference the original full-batch distance and neighbor selection.
    dist = np.linalg.norm(queries[:, None, :] - train[None, :, :], axis=2)
    neighbors = np.argpartition(dist, 3, axis=1)[:, :4]
    def vote(row):
        values, counts = np.unique(labels[row], return_counts=True)
        return values[np.argmax(counts)]
    expected = [vote(row) for row in neighbors]

    # Force two queries per block and verify that the final block is short.
    monkeypatch.setattr(_impl, "_DISTANCE_BLOCK_BYTES", 2 * train.nbytes, raising=False)
    norm = np.linalg.norm
    seen = []
    def track_norm(values, **kwargs):
        seen.append(values.shape)
        return norm(values, **kwargs)
    monkeypatch.setattr(_impl.np.linalg, "norm", track_norm)
    model = KNNClassifier(n_neighbors=4).fit(train, labels)
    assert model.predict(queries).tolist() == expected
    assert seen == [(2, 40, 6)] * 8 + [(1, 40, 6)]
