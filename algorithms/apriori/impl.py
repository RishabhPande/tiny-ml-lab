"""Apriori: frequent itemsets and association rules,
level by level, with downward closure doing the pruning

Market basket data is a pile of sets: each transaction
holds the items bought together. The interesting
patterns are the sets that turn up again and again,
and the rules of the form "baskets with A usually also
have B". Brute force cannot score every subset of items,
because a shop with a few hundred products has more
subsets than anyone can count. Apriori (Agrawal and
Srikant, 1994) gets around that with one plain fact,
downward closure: if a set is frequent, every subset of
it is frequent too, so any set with an infrequent subset
can be dropped without ever being counted. The algorithm
counts single items, keeps the frequent ones, joins them
into pairs, prunes pairs with an infrequent part, counts
again, and climbs one level at a time until no candidate
survives. The code below runs it on synthetic shopping
baskets where bread and butter travel together, and it
finds that pair and its rule easily. The break is the
same pruning, seen from the other side. A rare pair,
caviar and champagne, is planted so the two always appear
together and never apart: the rule between them has
confidence 1.0, the strongest a rule can be. But they
appear in only 6 of 240 baskets, a support of 0.025, so
at a minimum support of 0.10 the single items are pruned
at level one and the pair is never even counted. Apriori
does not weigh how sure a rule is, only how often its
items turn up, and a perfect rule about rare things is
invisible to it (numpy only).
Run: python algorithms/apriori/impl.py
"""

import itertools

import numpy as np


def _support_counts(transactions, candidates):
    """Return how many transactions contain each candidate."""
    counts = {candidate: 0 for candidate in candidates}
    for basket in transactions:
        for candidate in candidates:
            if candidate <= basket:
                counts[candidate] += 1
    return counts


def frequent_itemsets(transactions, min_support=0.10):
    """Return {frozenset: support} for every frequent itemset.

    Support is the share of transactions that contain the
    set. The search climbs level by level. Level one counts
    single items. Each later level joins the frequent sets
    of the level before into candidates one item bigger,
    drops any candidate that has a subset which is not
    frequent (that drop is the whole trick, and the whole
    blind spot), then counts what is left. It stops when a
    level produces no frequent set.
    """
    baskets = [frozenset(basket) for basket in transactions]
    n = len(baskets)
    if n == 0:
        raise ValueError("transactions must not be empty")
    if not 0.0 < float(min_support) <= 1.0:
        raise ValueError("min_support must be in (0, 1]")
    min_count = float(min_support) * n

    items = set()
    for basket in baskets:
        items.update(basket)
    candidates = {frozenset([item]) for item in items}

    frequent = {}
    size = 1
    while candidates:
        counts = _support_counts(baskets, candidates)
        level = {candidate: counts[candidate] / n
                 for candidate in candidates
                 if counts[candidate] >= min_count}
        if not level:
            break
        frequent.update(level)
        size += 1
        previous = list(level)
        joined = set()
        for first, second in itertools.combinations(previous, 2):
            union = first | second
            if len(union) == size:
                joined.add(union)
        candidates = {
            candidate for candidate in joined
            if all(frozenset(sub) in level
                   for sub in itertools.combinations(candidate, size - 1))
        }
    return frequent


def association_rules(frequent, min_confidence=0.5):
    """Return rules from frequent itemsets of size 2 or more.

    Each rule is a dict with antecedent, consequent,
    support, and confidence, where confidence is the
    support of the whole set divided by the support of
    the antecedent: of the baskets with the antecedent,
    the share that also carry the consequent.
    """
    rules = []
    for itemset, support in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for antecedent in itertools.combinations(itemset, r):
                antecedent = frozenset(antecedent)
                consequent = itemset - antecedent
                confidence = support / frequent[antecedent]
                if confidence >= float(min_confidence):
                    rules.append({
                        "antecedent": antecedent,
                        "consequent": consequent,
                        "support": support,
                        "confidence": confidence,
                    })
    rules.sort(key=lambda rule: (-rule["confidence"], -rule["support"]))
    return rules


def make_data():
    """Return 240 synthetic shopping baskets.

    One generator with a fixed seed fills the baskets in a
    fixed order, so every run sees the same numbers. Half
    the baskets draw the bread and butter pair, a third
    draw milk and eggs, a fifth draw coffee and sugar,
    and cheese, jam, and tea turn up alone as noise. The
    rare pair is planted by hand after the draw: the first
    6 baskets also get caviar and champagne, and those two
    items appear nowhere else, so each appears in exactly
    6 baskets and always with the other. Nothing is
    downloaded; every value is drawn or planted here.
    """
    rng = np.random.default_rng(42)
    baskets = []
    for _ in range(240):
        basket = set()
        if rng.random() < 0.50:
            basket.update(["bread", "butter"])
        if rng.random() < 0.34:
            basket.update(["milk", "eggs"])
        if rng.random() < 0.22:
            basket.update(["coffee", "sugar"])
        for noise in ["cheese", "jam", "tea"]:
            if rng.random() < 0.05:
                basket.add(noise)
        baskets.append(basket)
    for basket in baskets[:6]:
        basket.update(["caviar", "champagne"])
    return baskets


if __name__ == "__main__":
    baskets = make_data()
    frequent = frequent_itemsets(baskets, min_support=0.10)
    rules = association_rules(frequent, min_confidence=0.5)

    print("Synthetic data: 240 baskets, bread and butter in about")
    print("half of them, milk and eggs in about a third")
    print(f"frequent itemsets at minimum support 0.10: {len(frequent)}")
    pair = frozenset(["bread", "butter"])
    print(f"support of bread and butter together: {frequent[pair]:.3f}")
    for rule in rules[:3]:
        left = ", ".join(sorted(rule["antecedent"]))
        right = ", ".join(sorted(rule["consequent"]))
        print(f"rule {left} -> {right}: confidence "
              f"{rule['confidence']:.3f}, support {rule['support']:.3f}")
    print("the planted pairs are found, and the rules are strong")

    rare = [itemset for itemset in frequent
            if "caviar" in itemset or "champagne" in itemset]
    print("\nfrequent itemsets naming caviar or champagne: "
          f"{len(rare)}")
    print("yet caviar and champagne appear together in 6 baskets,")
    print("always together and never apart, a rule of confidence 1.0")
    print("at support 0.025 the single items are pruned at level one,")
    print("so the pair is never counted: a perfect rule about rare")
    print("things is invisible to a support threshold")
