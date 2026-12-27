# Exact weighted-tree equipartition

Research accompanying [issue #2](https://github.com/r-barnes/networkx/issues/2).
This result applies to every tree, including D4, D6 and D8 drainage trees.
It does not rely on a bound on degree, geometry, or deviation/average.

## Result

For nonnegative rational vertex weights and a requested number q of nonempty
connected pieces, minimizing the maximum absolute deviation from the mean
piece weight can be done in polynomial time in the binary input size. The
range-feasibility subroutine takes O(n q^4 log(q+1)) arithmetic/comparison
operations, independent of the magnitude or precision of the weights. A
comparison-parametric search also gives a strongly polynomial exact optimum
in the real arithmetic model.

The fixed-range problem was previously solved in O(n q^4) by Ito, Uno, Zhou
and Nishizeki, *Partitioning a Weighted Tree to Subtrees of Almost Uniform
Size*, ISAAC 2008, [Theorem 1](https://www.ecei.tohoku.ac.jp/alg/nishizeki/sub/j/DVD/PDF_P/P109.pdf).
The proof below uses ordinary sorting rather than their specialized bucketing.

## Decision proof

Root the tree and process children individually. Each stage is a connected
processed subtree with fixed total B. State k contains all attainable weights
x of the component containing the root of that stage, after k other components
have been closed, each having weight between L and U.

Set h=U-L >= 0. Since the closed components have total between kL and kU,

    B-kU <= x <= B-kL.

Thus the diameter of the attainable set is at most k h.

Represent each maximal cluster of attainable weights separated by gaps of
at most h by its closed span. Every width-h closed query interval intersects
the cluster iff it intersects the span: it cannot fit inside a gap within
the span without touching an attainable point. Equivalently, two sets are
window-equivalent when every width-h query hits both or neither.

Window equivalence is a congruence for unions and Minkowski sums (translate
the query by the other summand, then replace the first set; repeat for the
second set). For two spans [a,b], [c,d], their Minkowski sum is the span
[a+c,b+d]. Two spans in left-endpoint order can be merged when the gap is
at most h, preserving window equivalence.

Initialize each single vertex with state 0 equal to its singleton weight.
For a child-fold, combine parent state i with child state j:

* Keep the edge: add the open weights; output state i+j.
* Cut the edge: require a width-h query [L,U] to hit child state j; retain
  the parent open weight; output state i+j+1.

Sort candidate spans by their left endpoints, then greedily coalesce spans
separated by at most h. This is exactly the transition on window-equivalent
representations. At the final root, accept iff state q-1 hits [L,U].
The cut/keep recurrence enumerates all partitions by deleting edges, and on
a tree these are precisely the partitions into connected components.

For h>0, if r clusters are nonempty and r>1, their left endpoints are
separated by >h and belong to the above band. Therefore (r-1)h < k h,
so r <= max(1,k). For h=0 the band is a singleton and there is at most
one interval. No truncation of open weights or numerical slack is needed.

There are O(n) child folds, q^2 count pairs, and O(q^2) candidate interval
pairs per count pair. The executable reference scans O(q^3) count pairs
including unsuccessful matches; only O(q^2) of those generate candidates.
Sorting all candidate lists costs O(q^4 log(q+1)) per fold. The compressed
tables have O(q^2) intervals. This counts arithmetic/comparison operations;
exact integer bit costs are polynomial as every endpoint is a sum of input
node weights (or bounds used in comparisons).

Witness recovery: store the chosen transitions and request a point in a
width-h window, or use decision self-reduction. Fix each edge in turn to
cut/keep by restricting its transition; retain whichever choice is feasible.
The count invariant and proof remain valid. At most n-1 additional probes
suffice. The Lean reference returns the decision and optimal deviation, not
a reconstructed partition.

## Optimizing exactly

Write the input rational weights as b_v / D with common positive integer
denominator D. Scale vertex weights to q b_v and use scaled mean
A = sum_v b_v. Every attainable maximum absolute deviation is then an
integer. Feasibility at deviation d is monotone for integer d >= 0.
An upper bound is q A (assuming nonnegative input and 1 <= q <= n,
since any q-1 edge cuts give a partition). Binary search for the first
feasible integer needs O(log(q A+1)) probes, with the zero upper bound
handled directly. Divide the exact answer by qD. The denominator's bit
length is polynomial in the input length, so this is a polynomial bit-time
algorithm and also applies to exact dyadic representations of IEEE floats.

For arbitrary exact real weights the simple sort/merge decision oracle can
be used for strongly polynomial parametric search. Let T be its operation
bound above. Check d=0 first, and otherwise bracket the optimum by an
infeasible lo and feasible hi (e.g. total weight). Symbolically execute the
decision oracle at an unspecified d in (lo,hi). Along a fixed execution path
interval endpoints are constants (sums of vertex weights), and comparisons
involving d are comparisons against constant thresholds, since L=A-d,
U=A+d and h=2d. At a threshold t strictly inside the bracket, run the
numeric oracle at t; set hi=t if feasible, else lo=t. Take the branch valid
in the updated open interval; the previous branch outcomes remain valid.
Comparisons at the bracket boundary or outside require no probe. The
symbolic trace is then constant on the resulting open interval. It cannot
return true: the set of feasible deviations is a closed ray (there are
finitely many partitions), and lo is infeasible. Hence the trace returns
false and the feasible hi is exactly optimal. There are at most T numeric
probes, costing O(T^2) arithmetic/comparison operations, independent of
weight precision. Retrieve a witness at hi.

## Checked Lean results

`Equipartition.lean` uses only Lean 4's Std library and integer arithmetic.
Checked with Lean 4.19.0:

    lean Equipartition.lean

* `mass_bound`, `cluster_bound`: conservation and interval-count bound.
* `sum_congr`, `union_congr`, `merge_spans`: window-equivalence algebra.
* `attach_iff`, `dp_correct`: cut/keep semantics and general recurrence.
* `compress_correct`, `compress_gaps`: actual sorting and coalescing.
* `candidates_correct`, `table_correct`, `feasible_correct`: executable
  interval-list DP is equivalent to the cut/keep relation.
* `compressed_length_bound`: every in-range stored table entry contains
  at most max(1,k) spans, including width zero.
* `decision_monotone`, `firstTrue_spec`, `optimalDeviation_correct`:
  executable exact integer optimizer returns the least feasible deviation
  given a feasible upper bound.

No sorry, admit or custom axioms. The three principal executable theorems
depend only on Lean's standard axioms (propext, Classical.choice, Quot.sound).
The test at the end evaluates the exact optimum of a three-vertex example.

The graph-to-rooted-fold encoding, rational scaling, operation-count
analysis, witness self-reduction, and strongly polynomial real parametric
search are mathematical proofs above, not separately machine-checked cost
or graph-model theorems. The executable Lean integer reference is not a
production NetworkX implementation; no production sources were modified.
