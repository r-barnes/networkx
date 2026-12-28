"""Tests for exact equipartition objectives."""

import random
from fractions import Fraction

import pytest

import networkx as nx
from networkx.algorithms.tree.tests.test_minmax_partitioning import (
    brute_force,
    check_partition,
    part_weights,
    weighted,
)


def deviations(parts):
    return [abs(len(parts) * x - sum(parts)) for x in parts]


objectives = [
    (nx.min_max_absolute_deviation_tree_partition, lambda p: max(deviations(p))),
    (nx.min_range_tree_partition, lambda p: max(p) - min(p)),
    (nx.min_total_absolute_deviation_tree_partition, lambda p: sum(deviations(p))),
    (
        nx.min_sum_squared_deviation_tree_partition,
        lambda p: sum(d * d for d in deviations(p)),
    ),
]


def check_optimum(T, q, func, objective, node_weight=None):
    parts = func(T, q, node_weight=node_weight)
    check_partition(T, parts, q)
    weights = part_weights(T, parts, node_weight=node_weight)
    assert weights == sorted(weights, reverse=True)
    assert objective(weights) == brute_force(
        T, q, objective, min, node_weight=node_weight
    )


@pytest.mark.parametrize("func,objective", objectives)
def test_random_trees(func, objective):
    rng = random.Random(0)
    for n in range(1, 10):
        for _ in range(5):
            T = nx.random_labeled_tree(n, seed=rng)
            weighted(T, [rng.randrange(15) for _ in T])
            for q in range(1, n + 1):
                check_optimum(T, q, func, objective, "weight")
                check_optimum(T, q, func, objective)


@pytest.mark.parametrize("func,objective", objectives)
def test_zero_and_missing_weights(func, objective):
    T = nx.path_graph(5)
    nx.set_node_attributes(T, {0: 0, 2: 0, 4: 0}, "weight")
    check_optimum(T, 3, func, objective, "weight")
    nx.set_node_attributes(T, 0, "weight")
    check_optimum(T, 3, func, objective, "weight")


@pytest.mark.parametrize("func,objective", objectives)
def test_validation(func, objective):
    for graph in [nx.DiGraph, nx.MultiGraph]:
        with pytest.raises(nx.NetworkXNotImplemented):
            func(nx.path_graph(3, create_using=graph), 2)
    with pytest.raises(nx.NotATree):
        func(nx.cycle_graph(3), 2)
    with pytest.raises(nx.NetworkXPointlessConcept):
        func(nx.null_graph(), 1)
    for q in [0, 4, 2.0, True]:
        with pytest.raises(nx.NetworkXError):
            func(nx.path_graph(3), q)
    for w in [-1, float("inf"), float("nan"), "bad"]:
        with pytest.raises(nx.NetworkXError):
            func(weighted(nx.path_graph(3), [w, 1, 1]), 2, node_weight="weight")


@pytest.mark.parametrize("func,objective", objectives[1:])
def test_integer_only(func, objective):
    with pytest.raises(nx.NetworkXError, match="integers"):
        func(
            weighted(nx.path_graph(5), [1, 1, 1, Fraction(3, 2), 1]),
            3,
            node_weight="weight",
        )


def test_exact_rational_weights():
    T = weighted(
        nx.path_graph(7),
        [Fraction(1, 3), Fraction(5, 7), 0, 2**54 + 1, 1, Fraction(1, 8), 2**54],
    )
    for q in range(1, 8):
        check_optimum(T, q, *objectives[0], node_weight="weight")


def test_exact_binary_float_weights():
    T = weighted(nx.path_graph(6), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    parts = objectives[0][0](T, 3, node_weight="weight")
    nx.set_node_attributes(
        T, {v: Fraction(d["weight"]) for v, d in T.nodes(data=True)}, "weight"
    )
    assert objectives[0][1](
        part_weights(T, parts, node_weight="weight")
    ) == brute_force(T, 3, objectives[0][1], min, node_weight="weight")


def test_range_regression():
    T = weighted(nx.Graph([(1, 0), (2, 0), (3, 2), (4, 0)]), [39, 4, 23, 11, 1])
    check_optimum(T, 4, *objectives[1], node_weight="weight")


@pytest.mark.parametrize("func,objective", objectives)
def test_mixed_labels(func, objective):
    T = nx.relabel_nodes(nx.star_graph(7), {1: ("a",), 2: "b"})
    check_optimum(T, 4, func, objective)


@pytest.mark.parametrize("func,objective", objectives)
def test_long_path(func, objective):
    T = nx.path_graph(2000)
    parts = func(T, 4)
    check_partition(T, parts, 4)
    assert objective(part_weights(T, parts)) == 0


@pytest.mark.parametrize("squared", [False, True])
def test_lower_envelope(squared):
    """Both penalties retain an attaining state at every extension."""
    from networkx.algorithms.tree.equipartition import _lower_envelope

    rng = random.Random(13)
    for _ in range(100):
        q, W = rng.randint(2, 10), rng.randint(0, 100)
        table = {
            (k, x): (rng.randrange(200), None)
            for k in range(3)
            for x in rng.sample(range(40), 12)
        }
        envelope = _lower_envelope(table, q, W, 50, 100, squared)

        def value(x, entry, t):
            d = q * (x + t) - W
            return entry[0] + (d * d if squared else max(0, d))

        for k in range(3):
            for t in range(51):
                assert min(
                    value(x, e, t) for (i, x), e in envelope.items() if i == k
                ) == min(value(x, e, t) for (i, x), e in table.items() if i == k)


def test_contracted_greedy_oracles():
    from networkx.algorithms.tree.equipartition import _Tree
    from networkx.algorithms.tree.minmax_partitioning import (
        _maxmin_probe,
        _minmax_probe,
    )

    rng = random.Random(21)
    for _ in range(20):
        T = nx.random_labeled_tree(20, seed=rng)
        root = 0
        parent = {v: u for u, v in nx.bfs_edges(T, root)}
        weights = {v: rng.randrange(10) for v in T}
        tree = _Tree(root, parent, weights)
        for minmax in [True, False]:
            for threshold in range(
                tree.max_weight if minmax else 0, tree.total[root] + 1
            ):
                q = rng.randrange(1, len(T) + 1)
                cuts, bound = tree.greedy(q, threshold, minmax)
                if minmax:
                    full, full_bound = _minmax_probe(
                        root, tree.children, weights, {}, q, threshold
                    )
                else:
                    full, full_bound = _maxmin_probe(parent, weights, {}, q, threshold)
                assert (cuts is None) == (full is None)
                if minmax or cuts is not None:
                    assert bound == full_bound
                else:
                    assert full_bound <= bound < threshold


def test_iterative_window_traceback():
    from networkx.algorithms.tree.equipartition import _Tree, _part_weights

    n = 3000
    tree = _Tree(0, {v: v - 1 for v in range(1, n)}, dict.fromkeys(range(n), 1))
    cuts = tree.solve(3, 999, 1001, witness=True)
    assert len(cuts) == 2
    assert all(999 <= w <= 1001 for w in _part_weights(tree, cuts))
