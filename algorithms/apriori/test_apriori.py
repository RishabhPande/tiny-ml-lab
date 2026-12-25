"""Tests for apriori: the planted shopping pairs come
back with the right supports and confidence 1.0 rules,
checked against a brute force count of every subset,
while caviar and champagne, always together and never
apart in 6 baskets, produce no frequent itemset at all
at a minimum support of 0.10.
"""

import itertools
import os

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "impl_apriori",
    os.path.join(os.path.dirname(__file__), "impl.py"),
)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)
frequent_itemsets = _impl.frequent_itemsets
association_rules = _impl.association_rules
make_data = _impl.make_data


def test_works():
    """The planted pairs are found, exactly, at the right supports."""
    baskets = make_data()
    assert len(baskets) == 240

    frequent = frequent_itemsets(baskets, min_support=0.10)
    assert len(frequent) == 27

    # Each planted pair travels together or not at all on
    # this fixed seed, so an item and its pair share one
    # support: bread and butter 0.521, milk and eggs
    # 0.371, coffee and sugar 0.238.
    for item, pair, support in [
        ("bread", frozenset(["bread", "butter"]), 0.521),
        ("milk", frozenset(["milk", "eggs"]), 0.371),
        ("coffee", frozenset(["coffee", "sugar"]), 0.238),
    ]:
        assert abs(frequent[frozenset([item])] - support) < 0.005
        assert abs(frequent[pair] - support) < 0.005

    # The level by level search finds exactly what brute
    # force finds: count every subset of the 10 items by
    # hand and compare the full dictionaries.
    items = set()
    for basket in baskets:
        items.update(basket)
    brute = {}
    for size in range(1, len(items) + 1):
        for combo in itertools.combinations(sorted(items), size):
            candidate = frozenset(combo)
            count = sum(1 for basket in baskets
                        if candidate <= basket)
            if count / len(baskets) >= 0.10:
                brute[candidate] = count / len(baskets)
    assert frequent == brute

    # Because the pairs never split, the rules between
    # partners have confidence exactly 1.0.
    rules = association_rules(frequent, min_confidence=0.5)
    by_pair = {(rule["antecedent"], rule["consequent"]): rule
               for rule in rules}
    key = (frozenset(["bread"]), frozenset(["butter"]))
    assert by_pair[key]["confidence"] == 1.0
    assert abs(by_pair[key]["support"] - 0.521) < 0.005


def test_breaks():
    """A perfect rule about rare items is never even counted.

    Caviar and champagne are planted in exactly the first
    6 baskets and nowhere else: each has support 0.025,
    they co-occur in every basket either one is in, and
    the rule between them would have confidence 1.0. At a
    minimum support of 0.10 the single items fail level
    one, downward closure prunes every set containing
    them, and the pair is never counted, so no frequent
    itemset and no rule names either item. Lower the
    threshold to 0.02 and the pair appears at once with
    its confidence 1.0 rules, which shows the threshold,
    not the data, hid it.
    """
    baskets = make_data()

    caviar_baskets = [b for b in baskets if "caviar" in b]
    champagne_baskets = [b for b in baskets if "champagne" in b]
    assert len(caviar_baskets) == 6
    assert len(champagne_baskets) == 6
    assert all("champagne" in b for b in caviar_baskets)
    assert all("caviar" in b for b in champagne_baskets)

    frequent = frequent_itemsets(baskets, min_support=0.10)
    assert not any("caviar" in itemset or "champagne" in itemset
                   for itemset in frequent)
    rules = association_rules(frequent, min_confidence=0.5)
    assert not any("caviar" in rule["antecedent"] | rule["consequent"]
                   or "champagne" in rule["antecedent"] | rule["consequent"]
                   for rule in rules)

    lowered = frequent_itemsets(baskets, min_support=0.02)
    pair = frozenset(["caviar", "champagne"])
    assert abs(lowered[pair] - 0.025) < 0.001
    rare_rules = association_rules(lowered, min_confidence=0.5)
    assert any(rule["antecedent"] == frozenset(["caviar"])
               and rule["consequent"] == frozenset(["champagne"])
               and rule["confidence"] == 1.0
               for rule in rare_rules)
