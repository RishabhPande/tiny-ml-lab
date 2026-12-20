"""Tests for hyperloglog: a sketch with 1024 registers
counts 10000 distinct items to a few percent and shrugs
off repeats exactly, but a sketch with 16 registers counts
1000 distinct items almost a third low.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_hyperloglog",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
HyperLogLog = _impl.HyperLogLog
make_stream = _impl.make_stream


def test_works():
    """A 1024 register sketch tracks the distinct count."""
    stream, distinct = make_stream()
    sketch = HyperLogLog(b=10)
    sketch.add_all(stream)

    # The stream really is the stream described: 12000
    # events over exactly 10000 distinct items.
    assert len(stream) == 12000
    assert len(set(stream)) == distinct
    assert sketch.m == 1024
    assert int(np.max(sketch.registers)) <= 64

    # The estimate lands within five percent of the truth.
    # The standard error at 1024 registers is about three
    # percent, and this fixed stream lands closer than that.
    est = sketch.estimate()
    assert abs(est - distinct) / distinct < 0.05

    # Repeats change nothing at all, exactly: feeding the
    # whole stream a second time brings the same hashes to
    # the same registers, so the estimate is identical.
    before = sketch.estimate()
    sketch.add_all(stream)
    assert sketch.estimate() == before

    # Small counts are counted closely too, thanks to the
    # small range correction: 100 distinct items read back
    # within ten percent, not as a wild harmonic mean.
    small = HyperLogLog(b=10)
    small.add_all(range(100))
    assert abs(small.estimate() - 100) / 100 < 0.10


def test_breaks():
    """A 16 register sketch counts 1000 items a third low.

    Sixteen registers give a standard error of about a
    quarter of the count, and the harmonic mean is built
    from just 16 runs of leading zeros, so a few unlucky
    hashes swing the whole answer. On items 0 to 999 the
    estimate comes back near 683, almost a third below the
    true 1000, while the 1024 register sketch counts the
    same items to within a couple of percent. Nothing in
    the sketch warns about this: it returns a plain number
    either way, and only the register count says how much
    that number can be trusted.
    """
    tiny = HyperLogLog(b=4)
    tiny.add_all(range(1000))

    good = HyperLogLog(b=10)
    good.add_all(range(1000))

    # The roomy sketch is close, the tiny one is not close
    # at all: its error is more than ten times larger.
    good_err = abs(good.estimate() - 1000) / 1000
    tiny_err = abs(tiny.estimate() - 1000) / 1000
    assert good_err < 0.05
    assert tiny_err > 0.20
    assert tiny_err > 10 * good_err

    # And it misses low by hundreds of items, a count an
    # exact set gets trivially right.
    assert tiny.estimate() < 800
    assert len(set(range(1000))) == 1000
