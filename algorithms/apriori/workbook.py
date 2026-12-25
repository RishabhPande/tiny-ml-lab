"""Apriori workbook: fill in the TODOs, then run this file.

Run: python workbook.py
It prints which parts are still TODO. Peek at impl.py only if stuck.
"""

def frequent_itemsets(transactions, min_support=0.10):
    """TODO: find every itemset whose support clears the threshold.

    Steps: turn each transaction into a frozenset and note
    how many there are. Start with one candidate per single
    item. Count how many baskets contain each candidate and
    keep the ones at or above min_support times the basket
    count. Join the survivors into candidates one item
    bigger, drop any candidate with a subset that is not
    frequent, and repeat until a level comes back empty.
    Return a dict mapping each frequent frozenset to its
    support, the share of baskets containing it.
    """
    raise NotImplementedError("TODO: implement frequent_itemsets")


def association_rules(frequent, min_confidence=0.5):
    """TODO: build the rules out of the frequent itemsets.

    Steps: for each frequent itemset of size 2 or more, try
    every non-empty proper subset as the antecedent, with
    the rest as the consequent. The confidence is the
    itemset support divided by the antecedent support.
    Keep rules at or above min_confidence as dicts with
    antecedent, consequent, support, and confidence.
    """
    raise NotImplementedError("TODO: implement association_rules")


def _check(name, fn):
    try:
        fn()
    except NotImplementedError:
        print(f"[TODO] {name} is not implemented yet")
        return False
    except Exception as exc:  # noqa: BLE001 - workbook feedback, not a test
        print(f"[ERROR] {name} raised {type(exc).__name__}: {exc}")
        return False
    print(f"[OK] {name} runs")
    return True


if __name__ == "__main__":
    baskets = (
        [["bread", "butter", "milk"]] * 40
        + [["bread", "butter"]] * 30
        + [["milk", "eggs"]] * 20
        + [["tea"]] * 10
    )
    holder = {}

    def _frequent():
        holder["frequent"] = frequent_itemsets(
            baskets, min_support=0.10)
        pair = frozenset(["bread", "butter"])
        if abs(holder["frequent"].get(pair, 0.0) - 0.7) > 1e-9:
            raise AssertionError("bread and butter support should be 0.7")

    def _rules():
        if "frequent" not in holder:
            raise NotImplementedError("TODO: implement frequent sets first")
        rules = association_rules(holder["frequent"], min_confidence=0.5)
        if not any(rule["antecedent"] == frozenset(["bread"])
                   and rule["consequent"] == frozenset(["butter"])
                   and rule["confidence"] == 1.0 for rule in rules):
            raise AssertionError("bread should imply butter at 1.0")

    def _pruned():
        if "frequent" not in holder:
            raise NotImplementedError("TODO: implement frequent sets first")
        if any("tea" in itemset and len(itemset) > 1
               for itemset in holder["frequent"]):
            raise AssertionError(
                "tea is frequent alone but pairs with nothing")

    results = [
        _check("frequent itemsets come back with the right support",
               _frequent),
        _check("bread implies butter at confidence 1.0", _rules),
        _check("infrequent subsets prune their supersets", _pruned),
    ]
    if all(results):
        print("Self-check OK. Now peek at impl.py and compare.")
    else:
        print("Keep going: fill the TODOs above and run again.")
