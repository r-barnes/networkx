"""Partition a node-weighted tree into connected parts of similar weight."""

from fractions import Fraction
from itertools import islice
from math import isqrt, lcm

import networkx as nx
from networkx.algorithms.tree.minmax_partitioning import (
    _children,
    _extend_cuts,
    _maxmin_probe,
    _minmax_probe,
    _rooted_weights,
    _search,
    _sorted_parts,
    _validate_q,
)

__all__ = [
    "min_max_absolute_deviation_tree_partition",
    "min_range_tree_partition",
    "min_total_absolute_deviation_tree_partition",
    "min_sum_squared_deviation_tree_partition",
]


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


class _Tree:
    def __init__(self, root, parent, weights):
        self.weights = weights
        self.root = root
        self.parent = parent
        self.children = _children(root, parent)
        self.total = weights.copy()
        self.max_weight = max(weights.values())
        for v, u in reversed(parent.items()):
            self.total[u] += self.total[v]

    def contract(self, lower):
        """Keep subtrees that can contain a part of weight at least lower."""
        order = [self.root]
        children = {}
        for v in order:
            children[v] = [c for c in self.children[v] if self.total[c] >= lower]
            order.extend(children[v])
        return children

    def greedy(self, q, threshold, minmax):
        if minmax:
            return _minmax_probe(
                self.root, self.children, self.weights, {}, q, threshold, self.total
            )
        children = self.contract(threshold)
        parent = {c: v for v, cs in children.items() for c in cs}
        weights = {
            v: self.total[v] - sum(self.total[c] for c in cs)
            for v, cs in children.items()
        }
        cuts, value = _maxmin_probe(parent, weights, {}, q, threshold)
        # Contracted light subtrees may become cuttable at lower thresholds.
        return cuts, threshold - 1 if cuts is None else value

    def fold(self, lower, initial, merge, trace=False):
        """Fold rooted subtrees, retaining intermediate tables only for traceback."""
        children = self.contract(lower)
        tables = {}
        for v, cs in reversed(children.items()):
            B = self.total[v] - sum(self.total[c] for c in cs)
            table = initial(B)
            if trace:
                stages = [table]
            for c in cs:
                B += self.total[c]
                child = tables[c][-1] if trace else tables.pop(c)
                table = merge(table, child, B, (c, v))
                if trace:
                    stages.append(table)
            tables[v] = stages if trace else table
        return tables, children

    def solve(self, q, lower, upper, witness=False):
        """Return feasibility, or a cut list (None if infeasible)."""
        lower = max(0, lower)
        W = self.total[self.root]
        if lower > upper or not q * lower <= W <= q * upper:
            return None if witness else False
        if lower == 0 or upper >= W:
            minmax = lower == 0
            if minmax and upper < self.max_weight:
                return None if witness else False
            cuts, _ = self.greedy(q, upper if minmax else lower, minmax)
            if not witness:
                return cuts is not None
            if cuts is not None:
                return _extend_cuts(self.parent, cuts, q) if minmax else cuts[: q - 1]
            return None

        # Table: number of closed parts -> spans of possible open masses.
        def initial(w):
            return {0: [(w, w)]} if w <= upper else {}

        def merge(table, child, B, edge):
            candidates = {}
            for i, a in table.items():
                for j, b in child.items():
                    if i + j < q:
                        candidates.setdefault(i + j, []).extend(
                            (x + z, y + t) for x, y in a for z, t in b
                        )
                    if i + j + 1 < q and _hits(b, lower, upper):
                        candidates.setdefault(i + j + 1, []).extend(a)
            result = {}
            for k, spans in candidates.items():
                # Open mass and unprocessed mass must fund q-k parts.
                # Never clip a span.
                min_open = max(0, (q - k) * lower - (W - B))
                max_open = min(upper, (q - k) * upper - (W - B))
                kept = [
                    span
                    for span in _compress(spans, upper - lower, max_open)
                    if span[1] >= min_open
                ]
                if kept:
                    result[k] = kept
            return result

        tables, active = self.fold(lower, initial, merge, witness)
        final = tables[self.root][-1] if witness else tables[self.root]
        if not _hits(final.get(q - 1, []), lower, upper):
            return None if witness else False
        if not witness:
            return True

        # Recover a feasible open mass for each query. A keep first
        # recovers a parent mass, then shifts the child's query.
        cuts = []

        def recover(v, stage, k, lo, hi):
            if stage == 0:
                return tables[v][0][0][0][0]
            c = active[v][stage - 1]
            i, j, span = _transition(
                tables[v][stage - 1], tables[c][-1], k, lo, hi, lower, upper
            )
            if span is None:
                cuts.append((c, v))
                yield (c, len(active[c]), j, lower, upper)
                return (yield (v, stage - 1, i, lo, hi))
            a, b = span
            x = yield (v, stage - 1, i, lo - b, hi - a)
            return x + (yield (c, len(active[c]), j, lo - x, hi - x))

        # Explicit generator stack avoids Python's recursion limit.
        stack = [recover(self.root, len(active[self.root]), q - 1, lower, upper)]
        mass = None
        while stack:
            try:
                stack.append(recover(*stack[-1].send(mass)))
                mass = None
            except StopIteration as done:
                mass = done.value
                stack.pop()
        assert lower <= mass <= upper and len(cuts) == q - 1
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


def _extreme_bounds(tree, q):
    W = tree.total[tree.root]

    def upper_probe(x):
        return tree.greedy(q, x, True)

    def lower_probe(x):
        return tree.greedy(q, x, False)

    a = _search(upper_probe, [], W, max(tree.max_weight, (W + q - 1) // q))
    _extend_cuts(tree.parent, a, q)
    b = _search(
        lower_probe,
        list(reversed(tree.parent.items())),
        min(tree.weights.values()),
        W // q,
    )
    b = b[: q - 1]
    return max(_part_weights(tree, a)), min(_part_weights(tree, b)), a, b


def _first_true(lo, hi, probe):
    """First feasible integer in [lo, hi], given a feasible hi."""
    while lo < hi:
        mid = (lo + hi) // 2
        if probe(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _maxdev_cuts(tree, q, bounds=None):
    W = tree.total[tree.root]
    M, m, a, b = _extreme_bounds(tree, q) if bounds is None else bounds
    lo = max(q * M - W, W - q * m)

    def deviation(cuts):
        return max(abs(q * x - W) for x in _part_weights(tree, cuts))

    incumbent = min((a, b), key=deviation)
    hi = deviation(incumbent)
    if lo == hi:
        return incumbent

    # Component weights are integral, so round the two endpoints inward.
    # This avoids constructing another copy of the tree with scaled weights.
    def probe(d, witness=False):
        return tree.solve(q, (W - d + q - 1) // q, (W + d) // q, witness)

    return probe(_first_true(lo, hi, probe), True)


def _range_cuts(tree, q):
    M, m, a, b = _extreme_bounds(tree, q)
    devcuts = _maxdev_cuts(tree, q, (M, m, a, b))

    def spread(cuts):
        weights = _part_weights(tree, cuts)
        return max(weights) - min(weights)

    incumbent = min((a, b, devcuts), key=spread)
    best = spread(incumbent)
    W = tree.total[tree.root]
    D = max(abs(q * x - W) for x in _part_weights(tree, devcuts))
    bound = max(M - m, (D + q - 1) // q)
    lower, upper = max(0, M - best + 1), M
    while lower <= m and best > bound:
        # If the lower endpoint excludes the negative optimal deviation,
        # the window must contain the positive one instead.
        if q * lower > W - D:
            upper = max(upper, (W + D + q - 1) // q)
            lower = max(lower, upper - best + 1)
        limit = m + best - 1
        if upper > limit:
            break
        # Minimum feasible upper endpoints are nondecreasing. Gallop
        # from the previous one, then bisect the last gap.
        start, step = upper, 1
        while not tree.solve(q, lower, upper):
            if upper == limit:
                return incumbent
            start = upper + 1
            upper = min(limit, upper + step)
            step *= 2
        upper = _first_true(start, upper, lambda u: tree.solve(q, lower, u))
        cuts = tree.solve(q, lower, upper, True)
        value = spread(cuts)
        if value < best:
            best, incumbent = value, cuts
        # Any skipped lower endpoint requires an upper endpoint < upper
        # to improve the incumbent, which is impossible by monotonicity.
        lower = max(lower + 1, upper - best + 1)
    return incumbent


def _lower_envelope(table, q, W, remaining, U, squared):
    """Retain states minimizing closed cost + cost of the extended open part.

    For each count, process open masses in decreasing order. Because the
    penalty is convex, a smaller mass can overtake a larger one only once.
    Store the first integer extension at which each state is optimal.
    """
    groups = {}
    for (k, x), entry in table.items():
        groups.setdefault(k, []).append((x, entry))
    result = {}
    for k, group in groups.items():
        if len(group) == 1:
            x, entry = group[0]
            result[k, x] = entry
            continue
        hull = []
        for x, entry in sorted(group, key=lambda pair: pair[0], reverse=True):
            start = 0
            while hull:
                y, old, old_start = hull[-1]
                # First t >= 0 with cost(x+t)+entry[0] <= cost(y+t)+old[0].
                delta = entry[0] - old[0]
                if squared:
                    dx, dy = q * x - W, q * y - W
                    start = max(
                        0, -((dy * dy - dx * dx - delta) // (2 * q * (dy - dx)))
                    )
                # For positive-part cost the difference of the penalties
                # rises from zero to q*(y-x), then stays constant.
                elif delta <= 0:
                    start = 0
                elif delta > q * (y - x):
                    start = float("inf")
                    break
                else:
                    start = max(0, (W + delta + q - 1) // q - y)
                if start > old_start:
                    break
                hull.pop()
            if not hull:
                start = 0
            if start != float("inf"):
                hull.append((x, entry, start))
        # No improving completion can extend past the remaining total
        # mass or the incumbent's component upper bound.
        tmax = min(remaining, max(0, U - min(x for x, _ in group)))
        for x, entry, start in hull:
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

    def initial(B):
        return {(0, B): (0, None)} if promising(0, B, 0, B) else {}

    def merge(table, child, B, edge):
        # The cheapest closure for each count is independent of the
        # parent's state.
        closed = {}
        for (j, y), (b, pb) in child.items():
            value = b + cost(y)
            if j not in closed or value < closed[j][0]:
                closed[j] = value, pb
        merged = {}

        def retain(k, x, value, pointer):
            key = k, x
            if (
                promising(k, x, value, B)
                and value < merged.get(key, (float("inf"),))[0]
            ):
                merged[key] = value, pointer

        for (i, x), (a, pa) in table.items():
            for (j, y), (b, pb) in child.items():
                retain(i + j, x + y, a + b, (pa, pb, None))
            for j, (b, pb) in closed.items():
                retain(i + j + 1, x, a + b, (pa, pb, edge))
        return _lower_envelope(merged, q, W, W - B, U, squared)

    tables, _ = tree.fold(L, initial, merge)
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
    tree = _Tree(root, parent, weights)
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
    A monotone endpoint search uses $O(W+1)$ compressed interval
    feasibility probes, where $W$ is the total integer node weight.
    Its worst-case running time is pseudo-polynomial in $W$, hence
    polynomial for unit weights.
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
