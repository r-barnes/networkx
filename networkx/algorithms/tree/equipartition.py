"""Partition a node-weighted tree into connected parts of similar weight."""

from fractions import Fraction
from itertools import islice
from math import isqrt, lcm

import networkx as nx
from networkx.algorithms.tree.minmax_partitioning import (
    _rooted_weights,
    _sorted_parts,
    _validate_q,
)

__all__ = [
    "min_max_absolute_deviation_tree_partition",
    "min_range_tree_partition",
    "min_total_absolute_deviation_tree_partition",
    "min_sum_squared_deviation_tree_partition",
]


def _children(root, parent):
    children = {v: [] for v in (*parent, root)}
    for v, u in parent.items():
        children[u].append(v)
    return children


def _compress(spans, width, upper):
    # Store only the endpoints of runs of attainable masses whose gaps
    # do not exceed the query width. Any window of that width intersects
    # a run iff it intersects an attainable mass in the run.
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


class _WindowTree:
    def __init__(self, root, parent, weights):
        self.weights = weights
        self.root = root
        self.parent = parent
        self.children = _children(root, parent)
        self.total = weights.copy()
        self.max_weight = max(weights.values())
        for v, u in reversed(list(parent.items())):
            self.total[u] += self.total[v]

    def solve(self, q, lower, upper, witness=False):
        """Return feasibility, or a cut list (None if infeasible)."""
        lower = max(0, lower)
        if lower > upper:
            return None if witness else False
        W = self.total[self.root]
        if not q * lower <= W <= q * upper:
            return None if witness else False
        if lower == 0:
            if upper < self.max_weight:
                return None if witness else False
            cuts = _minmax_probe(self, upper)
            if len(cuts) >= q:
                return None if witness else False
            return _extend_cuts(self, cuts, q) if witness else True
        if upper >= W:
            cuts, count = _maxmin_probe(self, lower)
            if count < q:
                return None if witness else False
            return cuts[: q - 1] if witness else True
        # Only visit subtrees capable of containing a closed component.
        order = [self.root]
        active = {}
        for v in order:
            active[v] = [c for c in self.children[v] if self.total[c] >= lower]
            order.extend(active[v])
        # A table maps the number of closed parts to runs of possible
        # weights of the open part containing the current vertex.
        tables = {}
        for v in reversed(order):
            w = self.total[v] - sum(self.total[c] for c in active[v])
            B = w
            table = {0: [(w, w)]} if w <= upper else {}
            if witness:
                stages = [table]
            for c in active[v]:
                B += self.total[c]
                child = tables[c][-1] if witness else tables.pop(c)
                candidates = {}
                for i, a in table.items():
                    for j, b in child.items():
                        if i + j < q:
                            candidates.setdefault(i + j, []).extend(
                                (x + z, y + t) for x, y in a for z, t in b
                            )
                        if i + j + 1 < q and _hits(b, lower, upper):
                            candidates.setdefault(i + j + 1, []).extend(a)
                table = {}
                for k, spans in candidates.items():
                    # The unfinished part plus all unprocessed mass must
                    # fund exactly q-k final components. Never clip a span.
                    min_open = max(0, (q - k) * lower - (W - B))
                    max_open = min(upper, (q - k) * upper - (W - B))
                    s = [
                        span
                        for span in _compress(spans, upper - lower, max_open)
                        if span[1] >= min_open
                    ]
                    if s:
                        table[k] = s
                if witness:
                    stages.append(table)
            tables[v] = stages if witness else table
        final = tables[self.root][-1] if witness else tables[self.root]
        if not _hits(final.get(q - 1, []), lower, upper):
            return None if witness else False
        if not witness:
            return True

        # Iterative traceback. Each goal is a stage, count and query window.
        # A keep first retrieves a parent mass, then shifts the child's query.
        # A cut retrieves both independent goals and returns the parent mass.
        cuts = []
        stack = [("goal", self.root, len(active[self.root]), q - 1, lower, upper)]
        values = []
        while stack:
            task = stack.pop()
            match task:
                case ("goal", v, stage, k, lo, hi):
                    if stage == 0:
                        x = tables[v][0][0][0][0]
                        assert lo <= x <= hi
                        values.append(x)
                        continue
                    c = active[v][stage - 1]
                    p, child = tables[v][stage - 1], tables[c][-1]
                    choice = _transition(p, child, k, lo, hi, lower, upper)
                    assert choice is not None
                    i, j, span = choice
                    if span is None:
                        cuts.append((c, v))
                        stack.append(("discard",))
                        stack.append(("goal", c, len(active[c]), j, lower, upper))
                        stack.append(("goal", v, stage - 1, i, lo, hi))
                    else:
                        a, b = span
                        stack.append(("keep", c, j, lo, hi))
                        stack.append(("goal", v, stage - 1, i, lo - b, hi - a))
                case ("keep", c, j, lo, hi):
                    x = values.pop()
                    stack.append(("add", x))
                    stack.append(("goal", c, len(active[c]), j, lo - x, hi - x))
                case ("add", x):
                    values.append(x + values.pop())
                case ("discard",):
                    values.pop()
        assert len(values) == 1 and lower <= values[0] <= upper
        assert len(cuts) == q - 1
        return cuts


def _transition(parent, child, k, lo, hi, lower, upper):
    for i, a in parent.items():
        j = k - i - 1
        if j in child and _hits(a, lo, hi) and _hits(child[j], lower, upper):
            return i, j, None
        j = k - i
        if j in child:
            for x, y in a:
                for z, t in child[j]:
                    if x + z <= hi and y + t >= lo:
                        return i, j, (z, t)
    return None


def _part_weights(tree, cuts):
    """Component weights using only paths between cut edges, not all vertices."""
    roots = {v for v, _ in cuts}
    roots.add(tree.root)
    masses = {v: tree.total[v] for v in roots}
    nearest = {v: v for v in roots}
    for v, _ in cuts:
        u = tree.parent[v]
        path = []
        while u not in nearest:
            path.append(u)
            u = tree.parent[u]
        ancestor = nearest[u]
        nearest.update(dict.fromkeys(path, ancestor))
        masses[ancestor] -= tree.total[v]
    return list(masses.values())


def _minmax_probe(tree, U):
    order = [tree.root]
    for v in order:
        order.extend(c for c in tree.children[v] if tree.total[c] > U)
    loads = {}
    cuts = []
    for v in reversed(order):
        w = tree.total[v] - sum(tree.total[c] for c in tree.children[v])
        for x, c in sorted(
            ((loads.get(c, tree.total[c]), c) for c in tree.children[v]),
            key=lambda pair: pair[0],
        ):
            if w + x <= U:
                w += x
            else:
                cuts.append((c, v))
        loads[v] = w
    return cuts


def _maxmin_probe(tree, L):
    order = [tree.root]
    for v in order:
        order.extend(c for c in tree.children[v] if tree.total[c] >= L)
    loads = {}
    cuts = []
    for v in reversed(order):
        w = tree.total[v] - sum(tree.total[c] for c in tree.children[v] if c in loads)
        for c in tree.children[v]:
            if c in loads:
                x = loads[c]
                if x >= L:
                    cuts.append((c, v))
                else:
                    w += x
        loads[v] = w
    return cuts, len(cuts) + (loads[tree.root] >= L)


def _extend_cuts(tree, cuts, q):
    if len(cuts) < q - 1:
        already = set(cuts)
        edges = tree.parent.items()
        cuts.extend(islice((e for e in edges if e not in already), q - 1 - len(cuts)))
    return cuts


def _minimum_maximum(tree, q, max_node):
    W = tree.total[tree.root]
    lo, hi = max(max_node, (W + q - 1) // q), W
    while lo < hi:
        mid = (lo + hi) // 2
        if len(_minmax_probe(tree, mid)) < q:
            hi = mid
        else:
            lo = mid + 1
    return lo, _extend_cuts(tree, _minmax_probe(tree, lo), q)


def _extreme_bounds(tree, q, max_node):
    W = tree.total[tree.root]
    M, minmax = _minimum_maximum(tree, q, max_node)
    lo, hi = 0, W // q
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _maxmin_probe(tree, mid)[1] >= q:
            lo = mid
        else:
            hi = mid - 1
    m = lo
    maxmin = _maxmin_probe(tree, m)[0][: q - 1]
    return M, m, minmax, maxmin


def _maxdev_cuts(tree, q, bounds=None):
    scaled = _WindowTree(
        tree.root, tree.parent, {v: q * w for v, w in tree.weights.items()}
    )
    W = tree.total[tree.root]
    M, m, a, b = (
        bounds if bounds is not None else _extreme_bounds(tree, q, tree.max_weight)
    )
    lo = max(q * M - W, W - q * m)
    hi, incumbent = min(
        (
            (max(abs(q * x - W) for x in _part_weights(tree, cuts)), cuts)
            for cuts in (a, b)
        ),
        key=lambda pair: pair[0],
    )
    if lo == hi:
        return incumbent
    while lo < hi:
        mid = (lo + hi) // 2
        if scaled.solve(q, W - mid, W + mid):
            hi = mid
        else:
            lo = mid + 1
    return scaled.solve(q, W - lo, W + lo, True)


def _range_cuts(tree, q):
    M, m, a, b = _extreme_bounds(tree, q, tree.max_weight)
    devcuts = _maxdev_cuts(tree, q, (M, m, a, b))

    def spread(cuts):
        weights = _part_weights(tree, cuts)
        return max(weights) - min(weights)

    incumbent = min((a, b, devcuts), key=spread)
    best = spread(incumbent)
    W = tree.total[tree.root]
    D = max(abs(q * x - W) for x in _part_weights(tree, devcuts))
    bound = max(M - m, (D + q - 1) // q)
    # Any improving minimum component weight lies in [M-best+1, m].
    # Infeasibility of [lo, hi+best-1] rules out the entire interval.
    stack = [(max(0, M - best + 1), m)]
    while stack and best > bound:
        lo, hi = stack.pop()
        lo = max(lo, M - best + 1)
        if lo > hi:
            continue
        cuts = tree.solve(q, lo, hi + best - 1, True)
        if cuts is None:
            continue
        if lo == hi:
            # Find the smallest feasible upper endpoint for this lower endpoint.
            left, right = M, max(_part_weights(tree, cuts))
            while left < right:
                mid = (left + right) // 2
                if tree.solve(q, lo, mid):
                    right = mid
                else:
                    left = mid + 1
            cuts = tree.solve(q, lo, left, True)
        value = spread(cuts)
        if value < best:
            best, incumbent = value, cuts
        if lo < hi:
            mid = (lo + hi) // 2
            stack.extend(((lo, mid), (mid + 1, hi)))
    return incumbent


def _pareto_l1(table, q):
    # For a fixed count, (closed overflow, closed overflow+q*open mass)
    # is a sufficient two-coordinate dominance order.
    result = {}
    groups = {}
    for (k, x), entry in table.items():
        groups.setdefault(k, []).append((x, entry))
    for k, group in groups.items():
        front = []
        best = float("inf")
        for x, entry in sorted(group, key=lambda item: item[0]):
            if entry[0] < best:
                best = entry[0]
                front.append((x, entry))
        best = float("inf")
        for x, entry in reversed(front):
            value = entry[0] + q * x
            if value < best:
                best = value
                result[k, x] = entry
    return result


def _envelope_squared(table, q, W, remaining, U):
    # a+(q*x-W+q*t)^2 differs from a line in t by a common quadratic.
    # Retain precisely a lower envelope of those lines for integer t>=0.
    result = {}
    groups = {}
    for (k, x), entry in table.items():
        groups.setdefault(k, []).append((x, entry))
    for k, group in groups.items():
        hull = []
        for x, entry in sorted(group, key=lambda item: item[0], reverse=True):
            d = q * x - W
            slope, intercept = 2 * q * d, entry[0] + d * d
            start = 0
            while hull:
                old_slope, old_intercept, old_start, _, _ = hull[-1]
                den = old_slope - slope
                start = max(0, -((old_intercept - intercept) // den))
                if start > old_start:
                    break
                hull.pop()
            if not hull:
                start = 0
            hull.append((slope, intercept, start, x, entry))
        tmax = min(remaining, max(0, U - min(x for x, _ in group)))
        for _, _, start, x, entry in hull:
            if start > tmax:
                break
            result[k, x] = entry
    return result


def _additive_cuts(tree, q, incumbent, squared):
    W = tree.total[tree.root]

    def cost(x):
        d = abs(q * x - W)
        return d * d if squared else max(0, q * x - W)

    E = sum(map(cost, _part_weights(tree, incumbent)))
    if E == 0:
        return incumbent

    # The optimum cannot exceed the incumbent; conservation bounds the
    # largest individual deviation more tightly than the full cost budget.
    dmax = isqrt(E * (q - 1) // q) if squared else E
    L = max(0, (W - dmax + q - 1) // q)
    U = (W + dmax) // q

    order = [tree.root]
    children = {}
    for v in order:
        children[v] = [c for c in tree.children[v] if tree.total[c] >= L]
        order.extend(children[v])

    def promising(k, x, value, B):
        if k >= q or x > U or value >= E:
            return False
        # Total signed deviation of the already closed components.
        S = q * (B - x) - k * W
        r = q - k
        d0 = q * x - W
        if not squared:
            # Unfinished components must cancel S; open mass cannot decrease.
            return value + max(0, -S, d0) < E
        if S * S >= (E - value) * r:
            return False
        # If open mass already exceeds the unconstrained optimum of the
        # remaining components, the constrained quadratic bound is stronger.
        if r > 1 and r * d0 > -S:
            return d0 * d0 * (r - 1) + (S + d0) ** 2 < (E - value) * (r - 1)
        return True

    tables = {}
    for v in reversed(order):
        B = tree.total[v] - sum(tree.total[c] for c in children[v])
        table = {(0, B): (0, None)} if promising(0, B, 0, B) else {}
        for c in children[v]:
            child = tables.pop(c)
            B += tree.total[c]
            # Cutting a child removes dependence on its open mass. Precompute
            # the cheapest closure once for every count.
            closed = {}
            for (j, y), (b, pb) in child.items():
                value = b + cost(y)
                if j not in closed or value < closed[j][0]:
                    closed[j] = value, pb
            merged = {}
            for (i, x), (a, pa) in table.items():
                for (j, y), (b, pb) in child.items():
                    k, mass, value = i + j, x + y, a + b
                    key = k, mass
                    if promising(k, mass, value, B) and (
                        key not in merged or value < merged[key][0]
                    ):
                        merged[key] = value, (pa, pb, None)
                for j, (b, pb) in closed.items():
                    k, value = i + j + 1, a + b
                    key = k, x
                    if promising(k, x, value, B) and (
                        key not in merged or value < merged[key][0]
                    ):
                        merged[key] = value, (pa, pb, (c, v))
            table = (
                _envelope_squared(merged, q, W, W - B, U)
                if squared
                else _pareto_l1(merged, q)
            )
        tables[v] = table
    best = min(
        (
            (a + cost(x), p)
            for (k, x), (a, p) in tables[tree.root].items()
            if k == q - 1
        ),
        key=lambda pair: pair[0],
        default=None,
    )
    if best is None or best[0] >= E:
        return incumbent
    stack = [best[1]]
    cuts = []
    while stack:
        pointer = stack.pop()
        if pointer is not None:
            a, b, edge = pointer
            stack.extend((a, b))
            if edge is not None:
                cuts.append(edge)
    return cuts


def _partition(T, q, node_weight, objective):
    root, parent, weights, edge_w = _rooted_weights(T, node_weight, None, exact=True)
    _validate_q(T, q)
    q = int(q)
    if not all(isinstance(w, int) for w in weights.values()):
        if objective != "maxdev":
            raise nx.NetworkXError("weights must be nonnegative integers")
        rational = {
            v: (
                Fraction(*w.as_integer_ratio())
                if hasattr(w, "as_integer_ratio")
                else Fraction(w)
            )
            for v, w in weights.items()
        }
        scale = lcm(*(w.denominator for w in rational.values()))
        weights = {v: int(w * scale) for v, w in rational.items()}
    tree = _WindowTree(root, parent, weights)
    if q == 1:
        cuts = []
    elif q == len(T) or tree.total[root] == 0:
        cuts = list(islice(parent.items(), q - 1))
    elif q == 2:
        # With two parts all four objectives minimize the same imbalance.
        v = min(parent, key=lambda v: abs(2 * tree.total[v] - tree.total[root]))
        cuts = [(v, parent[v])]
    elif objective == "range":
        cuts = _range_cuts(tree, q)
    else:
        cuts = _maxdev_cuts(tree, q)
        if objective != "maxdev":
            cuts = _additive_cuts(tree, q, cuts, objective == "squared")
    return _sorted_parts(T, cuts, parent, weights, edge_w, reverse=True)


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
@nx._dispatchable(graphs="T", node_attrs={"node_weight": 1})
def min_max_absolute_deviation_tree_partition(T, q, node_weight=None):
    """Partition a tree into connected parts minimizing the largest absolute deviation.

    Deviations are measured from the total node weight divided by `q`.
    Exactly ``q - 1`` tree edges are removed.

    Parameters
    ----------
    T : NetworkX Graph
        An undirected tree.
    q : int
        Number of parts. Must satisfy ``1 <= q <= len(T)``.
    node_weight : string or None, optional (default None)
        Node attribute to sum; a missing attribute defaults to 1.
        If None, every node has weight 1. Weights must be finite nonnegative real numbers.

    Returns
    -------
    partition : list of frozensets
        The node sets of the `q` parts, heaviest first.

    Raises
    ------
    NetworkXNotImplemented
        If `T` is directed or a multigraph.
    NetworkXPointlessConcept
        If `T` has no nodes.
    NotATree
        If `T` is not a tree.
    NetworkXError
        If `q` or a selected node weight is invalid.

    See Also
    --------
    min_max_tree_partition
    max_min_tree_partition

    Notes
    -----
    Rational weights, including the exact binary values of floats, are scaled
    to integers. Bisection uses a compressed interval dynamic program.
    The algorithm is polynomial in the bit length of rational weights.
    """
    return _partition(T, q, node_weight, "maxdev")


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
@nx._dispatchable(graphs="T", node_attrs={"node_weight": 1})
def min_range_tree_partition(T, q, node_weight=None):
    """Partition a tree into connected parts minimizing the difference between the largest and smallest part weights.

    Exactly ``q - 1`` tree edges are removed.

    Parameters
    ----------
    T : NetworkX Graph
        An undirected tree.
    q : int
        Number of parts. Must satisfy ``1 <= q <= len(T)``.
    node_weight : string or None, optional (default None)
        Node attribute to sum; a missing attribute defaults to 1.
        If None, every node has weight 1. Weights must be nonnegative integers.

    Returns
    -------
    partition : list of frozensets
        The node sets of the `q` parts, heaviest first.

    Raises
    ------
    NetworkXNotImplemented
        If `T` is directed or a multigraph.
    NetworkXPointlessConcept
        If `T` has no nodes.
    NotATree
        If `T` is not a tree.
    NetworkXError
        If `q` or a selected node weight is invalid.

    See Also
    --------
    min_max_tree_partition
    max_min_tree_partition

    Notes
    -----
    The algorithm searches windows of integer component weights using a
    compressed interval dynamic program. Its worst-case running time is
    pseudo-polynomial in the total weight, hence polynomial for unit weights.
    Large integer weights can nevertheless make the algorithm expensive.
    """
    return _partition(T, q, node_weight, "range")


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
@nx._dispatchable(graphs="T", node_attrs={"node_weight": 1})
def min_total_absolute_deviation_tree_partition(T, q, node_weight=None):
    """Partition a tree into connected parts minimizing the sum of absolute deviations.

    Deviations are measured from the total node weight divided by `q`.
    Exactly ``q - 1`` tree edges are removed.

    Parameters
    ----------
    T : NetworkX Graph
        An undirected tree.
    q : int
        Number of parts. Must satisfy ``1 <= q <= len(T)``.
    node_weight : string or None, optional (default None)
        Node attribute to sum; a missing attribute defaults to 1.
        If None, every node has weight 1. Weights must be nonnegative integers.

    Returns
    -------
    partition : list of frozensets
        The node sets of the `q` parts, heaviest first.

    Raises
    ------
    NetworkXNotImplemented
        If `T` is directed or a multigraph.
    NetworkXPointlessConcept
        If `T` has no nodes.
    NotATree
        If `T` is not a tree.
    NetworkXError
        If `q` or a selected node weight is invalid.

    See Also
    --------
    min_max_tree_partition
    max_min_tree_partition

    Notes
    -----
    A sparse dynamic program tracks the number of closed parts and the
    weight of the open part. Its worst-case running time is
    pseudo-polynomial in the total weight, hence polynomial for unit weights.
    Large integer weights can nevertheless make the algorithm expensive.
    """
    return _partition(T, q, node_weight, "absolute")


@nx.utils.not_implemented_for("directed")
@nx.utils.not_implemented_for("multigraph")
@nx._dispatchable(graphs="T", node_attrs={"node_weight": 1})
def min_sum_squared_deviation_tree_partition(T, q, node_weight=None):
    """Partition a tree into connected parts minimizing the sum of squared deviations.

    Deviations are measured from the total node weight divided by `q`.
    Exactly ``q - 1`` tree edges are removed.

    Parameters
    ----------
    T : NetworkX Graph
        An undirected tree.
    q : int
        Number of parts. Must satisfy ``1 <= q <= len(T)``.
    node_weight : string or None, optional (default None)
        Node attribute to sum; a missing attribute defaults to 1.
        If None, every node has weight 1. Weights must be nonnegative integers.

    Returns
    -------
    partition : list of frozensets
        The node sets of the `q` parts, heaviest first.

    Raises
    ------
    NetworkXNotImplemented
        If `T` is directed or a multigraph.
    NetworkXPointlessConcept
        If `T` has no nodes.
    NotATree
        If `T` is not a tree.
    NetworkXError
        If `q` or a selected node weight is invalid.

    See Also
    --------
    min_max_tree_partition
    max_min_tree_partition

    Notes
    -----
    A sparse dynamic program tracks the number of closed parts and the
    weight of the open part. Its worst-case running time is
    pseudo-polynomial in the total weight, hence polynomial for unit weights.
    Large integer weights can nevertheless make the algorithm expensive.
    """
    return _partition(T, q, node_weight, "squared")
