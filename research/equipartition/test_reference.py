from fractions import Fraction
from itertools import combinations
from random import Random

from reference import (
    max_absolute_deviation,
    minimum_additive_deviation,
    minimum_range,
    window_feasible,
)


def masses(root, parent, weights, cuts):
    cuts = set(cuts)
    parts = {v: weights[v] for v in weights}
    for v, u in reversed(list(parent.items())):
        if (v, u) not in cuts:
            parts[u] += parts.pop(v)
    return list(parts.values())


def objectives(parts, q, W):
    d = [abs(q * x - W) for x in parts]
    return max(d), max(parts) - min(parts), sum(d), sum(x*x for x in d)


def check(root, parent, w, q):
    W = sum(w.values())
    all_cuts = list(combinations(parent.items(), q - 1))
    values = [objectives(masses(root, parent, w, cuts), q, W) for cuts in all_cuts]
    algorithms = [
        max_absolute_deviation,
        minimum_range,
        minimum_additive_deviation,
        lambda *args: minimum_additive_deviation(*args, squared=True),
    ]
    for i, algorithm in enumerate(algorithms):
        if i == 1 and any(isinstance(x, Fraction) for x in w.values()):
            continue
        cuts = algorithm(root, parent, w, q)
        assert len(cuts) == len(set(cuts)) == q - 1
        assert set(cuts) <= set(parent.items())
        got = objectives(masses(root, parent, w, cuts), q, W)[i]
        assert got == min(x[i] for x in values), (parent, w, q, i, got, values)


def main():
    rng = Random(12)
    count = 0
    for n in range(1, 10):
        for _ in range(15):
            # Topological order (the reference requires only children after parents).
            parent = {v: rng.randrange(v) for v in range(1, n)}
            w = {v: rng.randrange(5) for v in range(n)}
            accum = w.copy()
            for v, u in reversed(list(parent.items())):
                accum[u] += accum[v]
            unit = dict.fromkeys(w, 1)
            for v, u in reversed(list(parent.items())):
                unit[u] += unit[v]
            for q in range(1, n + 1):
                check(0, parent, w, q)
                check(0, parent, accum, q)
                check(0, parent, unit, q)
                count += 3
            # Rational maximum deviation and fixed edge choices.
            rational = {v: Fraction(w[v], rng.randrange(1, 9)) for v in w}
            q = rng.randrange(1, n + 1)
            cuts = max_absolute_deviation(0, parent, rational, q)
            W = sum(rational.values())
            assert objectives(masses(0, parent, rational, cuts), q, W)[0] == min(
                objectives(masses(0, parent, rational, cut), q, W)[0]
                for cut in combinations(parent.items(), q - 1)
            )
            count += 1
    # Counterexample to the published MUP range algorithm.
    check(0, {1:0,2:0,3:2,4:0}, {0:39,1:4,2:23,3:11,4:1}, 4)
    assert not window_feasible(0, {}, {0:1}, 1, 0, 0)
    print(f"{count + 1} exhaustive comparison cases passed")


if __name__ == "__main__":
    main()
