"""Tests for reservoir-sampling: a reservoir of 1000
tracks the mix of a 10000 item stream, but a reservoir
of 10 misses a 1 percent slice of the same stream
completely and reports that the slice does not exist.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_reservoir_sampling",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
ReservoirSampler = _impl.ReservoirSampler
make_stream = _impl.make_stream


def test_works():
    """A 1000 slot reservoir tracks the stream mix."""
    stream = make_stream()

    # The stream really is the stream described: 10000
    # items, mean 4999.5, half of them even, and exactly
    # 100 of them in the rare slice at the end.
    assert len(stream) == 10000
    assert float(np.mean(stream)) == 4999.5
    assert sum(1 for x in stream if x % 2 == 0) == 5000
    assert sum(1 for x in stream if x >= 9900) == 100

    sampler = ReservoirSampler(k=1000)
    sampler.add_all(stream)
    sample = sampler.sample()

    # One pass, every item counted, exactly k kept, no
    # item kept twice, and every kept item is a real
    # stream item.
    assert sampler.seen == 10000
    assert len(sample) == 1000
    assert len(set(sample)) == 1000
    assert all(0 <= x < 10000 for x in sample)

    # The sample mean lands near the true mean. The
    # spread of a mean of 1000 draws here is about 90,
    # and this fixed seed lands closer than 300.
    assert abs(float(np.mean(sample)) - 4999.5) < 300.0

    # The even share reads back near one half.
    even_share = sum(1 for x in sample if x % 2 == 0) / len(sample)
    assert abs(even_share - 0.5) < 0.05

    # A short stream fills only as many slots as it has
    # items, and keeps all of them, in order.
    short = ReservoirSampler(k=100)
    short.add_all([7, 8, 9])
    assert short.sample() == [7, 8, 9]
    assert short.seen == 3


def test_breaks():
    """A 10 slot reservoir misses a 1 percent slice.

    The last 100 items of the stream are a rare kind,
    exactly 1 percent of the stream. Each of those items
    has the same chance of being kept as any other item,
    but with only 10 slots the sample holds 10 draws in
    total, and on this fixed seed every one of them lands
    on the common kind. The tiny sample therefore holds
    zero rare items and puts the rare share at exactly
    zero, a 100 percent miss: it says the kind does not
    exist at all. The 1000 slot reservoir on the same
    stream and the same seed finds 9 rare items and reads
    the share back at 0.009, near the true 0.010. Nothing
    in the tiny sample warns about this: it is a fair
    sample, just a very small one.
    """
    stream = make_stream()
    truth = 100 / 10000
    assert truth == 0.01

    tiny = ReservoirSampler(k=10)
    tiny.add_all(stream)
    tiny_sample = tiny.sample()
    tiny_rare = sum(1 for x in tiny_sample if x >= 9900)

    big = ReservoirSampler(k=1000)
    big.add_all(stream)
    big_sample = big.sample()
    big_rare = sum(1 for x in big_sample if x >= 9900)

    # The roomy reservoir sees the rare kind and reads
    # its share back close to the truth.
    assert big_rare == 9
    assert abs(big_rare / len(big_sample) - truth) < 0.005

    # The tiny reservoir misses the kind entirely: zero
    # found, share read as exactly zero, so the whole
    # 1 percent slice is reported as absent.
    assert len(tiny_sample) == 10
    assert tiny_rare == 0
    assert tiny_rare / len(tiny_sample) == 0.0
