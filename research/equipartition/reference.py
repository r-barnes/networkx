"""Exact node-weighted tree equipartition reference algorithms.

Inputs are the root, BFS-ordered child-to-parent mapping, and node weights,
as in the existing minmax_partitioning._rooted_weights helper. The caller
validates the tree, q, and nonnegative weights. Cuts are child-parent edges.
"""
from fractions import Fraction
from math import lcm


def _children(root, parent):
    children = {v: [] for v in (*parent, root)}
    for v, u in parent.items():
        children[u].append(v)
    return children


def _compress(spans, width, upper):
    result = []
    for lo, hi in sorted(spans):
        if lo > upper:
            break
        if result and lo <= result[-1][1] + width:
            a, b = result[-1]
            result[-1] = (a, max(b, hi))
        else:
            result.append((lo, hi))
    return result


def _hits(spans, lower, upper):
    return any(lo <= upper and hi >= lower for lo, hi in spans)


def window_feasible(root, parent, weights, q, lower, upper, fixed=None):
    """Can q connected parts have all their weights in [lower, upper]?"""
    lower = max(0, lower)
    if lower > upper:
        return False
    if fixed is None:
        fixed = {}
    children = _children(root, parent)
    tables = {}
    for v in (*reversed(parent), root):
        table = {0: [(weights[v], weights[v])]} if weights[v] <= upper else {}
        for c in children[v]:
            candidates = {}
            for i, a in table.items():
                for j, b in tables[c].items():
                    if fixed.get(c) is not True and i + j < q:
                        candidates.setdefault(i + j, []).extend(
                            (x + z, y + w) for x, y in a for z, w in b
                        )
                    if (
                        fixed.get(c) is not False
                        and i + j + 1 < q
                        and _hits(b, lower, upper)
                    ):
                        candidates.setdefault(i + j + 1, []).extend(a)
            table = {}
            for k, spans in candidates.items():
                spans = _compress(spans, upper - lower, upper)
                if spans:
                    table[k] = spans
            del tables[c]
        tables[v] = table
    return _hits(tables[root].get(q - 1, []), lower, upper)


def _window_cuts(root, parent, weights, q, lower, upper):
    # Decision self-reduction: retain a cut iff the partial assignment extends.
    fixed = {}
    for v in parent:
        fixed[v] = True
        if not window_feasible(root, parent, weights, q, lower, upper, fixed):
            fixed[v] = False
    return [(v, u) for v, u in parent.items() if fixed[v]]


def max_absolute_deviation(root, parent, weights, q):
    """Exact maximum absolute deviation, including rational/float weights."""
    rational = {v: Fraction(w) for v, w in weights.items()}
    scale = lcm(*(w.denominator for w in rational.values()))
    scaled = {v: int(w * scale * q) for v, w in rational.items()}
    mean = sum(scaled.values()) // q
    lo, hi = 0, sum(scaled.values())
    while lo < hi:
        mid = (lo + hi) // 2
        if window_feasible(root, parent, scaled, q, mean - mid, mean + mid):
            hi = mid
        else:
            lo = mid + 1
    return _window_cuts(root, parent, scaled, q, mean - lo, mean + lo)


def minimum_range(root, parent, weights, q):
    """Exact minimum range for nonnegative integer weights."""
    W = sum(weights.values())
    lower = upper = 0
    best = (0, W)
    while lower <= W and upper <= W:
        upper = max(lower, upper)
        if window_feasible(root, parent, weights, q, lower, upper):
            if upper - lower < best[1] - best[0]:
                best = lower, upper
            lower += 1
        else:
            upper += 1
    return _window_cuts(root, parent, weights, q, *best)


def minimum_additive_deviation(root, parent, weights, q, *, squared=False):
    """Exact L1 or squared deviation for nonnegative integer node weights."""
    W = sum(weights.values())

    def cost(x):
        d = abs(q * x - W)
        return d * d if squared else d

    children = _children(root, parent)
    tables = {}
    for v in (*reversed(parent), root):
        table = {(0, weights[v]): (0, None)}
        for c in children[v]:
            merged = {}
            for (i, x), (a, pa) in table.items():
                for (j, y), (b, pb) in tables[c].items():
                    # Store a cost and a shared backpointer, not copied cut sets.
                    for k, mass, value, edge in (
                        (i + j, x + y, a + b, None),
                        (i + j + 1, x, a + b + cost(y), (c, v)),
                    ):
                        key = k, mass
                        if k < q and (key not in merged or value < merged[key][0]):
                            merged[key] = value, (pa, pb, edge)
            table = merged
            del tables[c]
        tables[v] = table
    _, witness = min(
        ((a + cost(x), p) for (k, x), (a, p) in tables[root].items() if k == q - 1),
        key=lambda entry: entry[0],
    )
    cuts = []
    stack = [witness]
    while stack:
        pointer = stack.pop()
        if pointer is not None:
            a, b, edge = pointer
            stack.extend((a, b))
            if edge is not None:
                cuts.append(edge)
    return cuts
