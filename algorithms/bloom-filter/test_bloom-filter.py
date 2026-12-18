"""Tests for bloom-filter: a roomy filter never loses a
member and rarely cries wolf, but a filter packed far past
its size sets every bit and then says yes to everything.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_bloom_filter",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
BloomFilter = _impl.BloomFilter
false_positive_rate = _impl.false_positive_rate


def test_works():
    """A roomy filter keeps every member and few false alarms."""
    members = list(range(200))
    unseen = list(range(200, 1200))
    bloom = BloomFilter(n_bits=2048, n_hashes=7)
    bloom.add_all(members)

    # No false negatives, ever: every member is found.
    assert all(bloom.might_contain(item) for item in members)

    # The memory bargain, in numbers: 200 items live in 256
    # bytes and the measured false positive rate on 1000
    # unseen items stays under two percent, close to the
    # textbook estimate for these settings.
    assert bloom.n_bits // 8 == 256
    rate = false_positive_rate(bloom, unseen)
    assert rate < 0.02
    assert abs(rate - bloom.expected_false_positive_rate()) < 0.02

    # About half the bits are set at this load, as the
    # exp(-k n / m) estimate predicts, not almost none and
    # not almost all.
    fill = bloom.fill_fraction()
    assert 0.3 < fill < 0.8
    assert isinstance(fill, float)


def test_breaks():
    """A 32-bit filter holding 200 items says yes to everyone.

    Two hundred items at 7 hashes each throw 1400 darts at
    32 bits, so every bit ends up set. From then on the
    membership test cannot say no to anything: each unseen
    item finds all of its bits set and is waved through,
    and the false positive rate is not just bad, it is
    exactly one.
    """
    members = list(range(200))
    unseen = list(range(200, 1200))
    tiny = BloomFilter(n_bits=32, n_hashes=7)
    tiny.add_all(members)

    good = BloomFilter(n_bits=2048, n_hashes=7)
    good.add_all(members)
    good_rate = false_positive_rate(good, unseen)

    # The array is saturated: not one zero bit is left.
    assert tiny.fill_fraction() == 1.0
    assert int(np.sum(tiny.bits)) == 32

    # So every unseen item is a false positive, while the
    # roomy filter on the same data stays under two percent.
    rate = false_positive_rate(tiny, unseen)
    assert rate == 1.0
    assert rate > good_rate + 0.9

    # Members are still all found, which is the trap: the
    # one guarantee the filter advertises still holds, and
    # it is worthless on its own once nothing is filtered.
    assert all(tiny.might_contain(item) for item in members)
