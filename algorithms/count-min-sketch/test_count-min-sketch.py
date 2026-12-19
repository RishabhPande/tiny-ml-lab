"""Tests for count-min-sketch: a roomy sketch counts a
stream almost exactly and never undercounts, but a sketch
with almost no columns shares every counter so widely that
items seen once, and even items never seen, read as heavy.
"""

import os

import numpy as np

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_count_min_sketch",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
CountMinSketch = _impl.CountMinSketch
make_stream = _impl.make_stream


def test_works():
    """A roomy sketch tracks heavy and light items closely."""
    stream, truth = make_stream()
    sketch = CountMinSketch(width=2000, depth=5)
    sketch.update_all(stream)

    # The stream really is the stream described: 5100 events,
    # 1010 distinct items, and the table counted them all.
    assert len(stream) == 5100
    assert len(truth) == 1010
    assert sketch.total == 5100
    assert int(np.sum(sketch.table[0])) == 5100

    # Never an undercount, for any item, heavy or light.
    assert all(sketch.estimate(item) >= count
               for item, count in truth.items())

    # And barely an overcount: with 2000 columns and 5 rows
    # the worst error over all 1010 items is a few counts,
    # the heavy items land within one percent of the truth,
    # and items seen once read back as one or two.
    errors = [sketch.estimate(item) - count
              for item, count in truth.items()]
    assert max(errors) <= 5
    for item in range(10):
        assert abs(sketch.estimate(item) - truth[item]) <= 0.01 * truth[item]
    assert max(sketch.estimate(item) for item in range(10, 1010)) <= 5
    assert sketch.estimate(99999) <= 5

    # The heavy hitter hunt finds exactly the ten heavy
    # items, no light item borrowed enough counts to join.
    assert sketch.heavy_hitters(range(1010), 200) == list(range(10))


def test_breaks():
    """An 8-column sketch thinks items seen once are heavy.

    Eight columns and three rows give 24 counters for 1010
    distinct items, so every counter is shared by hundreds
    of items and the heavy items pour hundreds of counts
    into almost all of them. The minimum over rows cannot
    rescue an estimate when every row is crowded: an item
    seen once reads back above a hundred, an item never
    seen at all reads back above a hundred too, and the
    heavy hitter hunt returns hundreds of names instead
    of ten.
    """
    stream, truth = make_stream()
    tiny = CountMinSketch(width=8, depth=3)
    tiny.update_all(stream)

    good = CountMinSketch(width=2000, depth=5)
    good.update_all(stream)

    # Every single light item, true count one, is inflated
    # past a hundred by counts borrowed from its neighbours.
    light = [tiny.estimate(item) for item in range(10, 1010)]
    assert min(light) > 100
    assert max(light) > 10 * max(
        good.estimate(item) for item in range(10, 1010))

    # An item that never appeared gets a count above a
    # hundred out of thin air, where the roomy sketch
    # correctly gives it almost nothing.
    assert tiny.estimate(99999) > 100
    assert good.estimate(99999) <= 5

    # The hunt for heavy hitters collapses: hundreds of
    # candidates clear the bar that only ten items earn.
    hits = tiny.heavy_hitters(range(1010), 200)
    assert len(hits) > 200
    assert good.heavy_hitters(range(1010), 200) == list(range(10))

    # The one guarantee still holds, which is the trap:
    # nothing is undercounted, even here. A sketch that
    # only ever errs upward gives no warning that its
    # numbers have stopped meaning anything.
    assert all(tiny.estimate(item) >= count
               for item, count in truth.items())
