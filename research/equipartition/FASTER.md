# Faster almost-uniform tree partitioning

This sharpens the feasibility bounds in README.md for nonnegative node weights.
It also gives flow-skeleton-sensitive bounds. All bounds below are for **one**
fixed window [L,U] and exactly q components; optimization adds oracle calls.

## Prune the open-part state

We may assume 0 <= L <= U, replacing a negative L by zero (all weights are
nonnegative). If U=0, feasibility is trivial: every node must have zero weight.
Otherwise let h=U-L. At a child-fold stage with total weight B, maintain a
list of interval spans for each closed-component count k<q. After forming
candidate intervals, discard those whose **left endpoint exceeds U**; keep
other spans intact, even when their right endpoint exceeds U.

For correctness it now suffices to preserve all width-h queries [a,a+h]
whose upper endpoint is at most U. Trimming a span wholly above U preserves
this property. The property is preserved under Minkowski sums of nonnegative
weights because translating the query by a nonnegative summand never raises
its upper endpoint. Union and the cut test [L,U] also preserve it. This
justifies pruning while avoiding unsafe clipping/fabrication of endpoints.
All retained endpoints are attainable before span filling, so the mass band
B-kU <= x <= B-kL still bounds them.

## Linear aggregate table size

At a stage containing s original vertices, set m=min(q,s). A nonempty count
k has k<m and, because the open part minimum is at most U,

    kL <= B <= (k+1)U.

Let l and k be the smallest and largest nonempty counts, respectively, and c
their number. Then c<=k-l+1 and

    c U <= (k-l+1) U <= 2U+k h <= 2U+m h.

If h>0, let r be the largest number of clusters for any one count. The
earlier mass-band result gives r<=m. Distinct cluster starts lie in [0,U]
and are separated by >h, so r h <= U+h. Therefore, using 0<=h<=U,

    c r U <= (2U+m h) r
            <= 2U m + m(U+h)
            <= 4U m.

Cancel U>0: **there are at most 4m spans in the entire stage table**.
At h=0 each count is a singleton and at most two counts are possible.

This is a uniform bound, including d arbitrarily close to zero. The same
argument bounds the number of width-h buckets allocated across all counts:
for a given k, bucket the possible left endpoints from max(0,B-kU) through
min(U,B-kL); there are at most min(k+1,floor(U/h)+1) buckets. Every candidate
in one bucket can be coalesced into a single span, then scan the buckets in
order to finish canonical coalescence. For an empty band, allocate nothing.

## Amortized candidate cost

Represent each stage as a flat list of (count,lo,hi) records. If two stages
contain a and b original vertices, the keep/cut transitions produce
O(min(q,a) min(q,b)) candidates. For cuts one can precompute each child's
feasible counts, or simply test the child intervals as they are enumerated.

The key point is that the total across a tree is not O(n q^2). Define

    F(s) = s^2                if s<=q
           2qs-q^2             otherwise.

For nonnegative a,b,

    min(q,a) min(q,b) <= F(a+b)-F(a)-F(b).

Summing over all binary child folds telescopes, giving at most F(n)<=2qn.
There are n-1 child folds. Bucket initialization/scanning also costs O(nq)
in total, since there are O(q) bucket positions in any stage. Thus:

* Comparison sorting: O(n q log(q+1)) arithmetic/comparison operations.
* Direct addressed width-h buckets: O(n q) arithmetic operations on exact
  integer/rational inputs, counting division/floor as arithmetic operations;
  bit complexity is polynomial. No q^2 matrix of count pairs is needed.
* If a pure real comparison model does not provide floor, use sorting (or
  binary search among bounded bin boundaries), yielding O(n q log(q+1)).
* Compressed state tables are O(q) per stage, O(nq) if keeping all tables.

For exact rational optimization on the scaled integer deviation lattice,
multiply by O(log(q A_scaled+1)) probes, as in README.md. The symbolic
threshold-search construction for the sorting version also still works
with pruning (comparisons with U=A+d have constant thresholds within each
fixed execution path), giving a strongly polynomial exact-real optimum.

## Additional flow-skeleton speedup

Let S be the number of retained nodes in the tree rooted at the outlet after
collapsing each maximal subtree of total weight <L into its parent. This is
the threshold channel skeleton in a single-flow drainage tree. The collapse
is safe because no such subtree can contain a closed component of weight >=L.

If L>0, skeleton leaves have disjoint weight at least L; hence there are at
most W/L leaves, and at most W/L-1 branching vertices or extra heavy-child
folds (after the first heavy child). This does not require a degree bound.
In the normal target regime d<=A/2, L>=A/2, hence W/L<=2q.

A first-heavy-child fold combines a singleton base state with the child's
table, costing O(q) with buckets. A subsequent heavy-child fold combines
processed subtrees of weights B1,B2 each >=L. Since any retained count is
at most B_i/L, the aggregate span bound implies cost O(B1 B2 / L^2).
Each pair of original vertices is charged at most once by the product
B1*B2, so summing these products gives at most W^2/2 (weighted pair sum).
Consequently:

    O(n + S q + (W/L)^2)
    = O(n + S q + q^2)  when d<=A/2,

with direct buckets, or an extra O(log(q+1)) on the non-preprocessing terms
with sorting. The general O(nq) bound is still available. Single-flow
geometry is useful insofar as the skeleton is small, not merely because
D4/D6/D8 have bounded degree. There is no universal sublinear bound on S
from the neighborhood stencil alone (e.g. long drainage paths).

## Lean verification

Improved.lean checks the new pruning/window-sum lemmas, the count-band
inequality, cluster start cap, aggregate table bound 4m, and the potential
inequality together with its telescoping O(nq) charging bound.

    lean -o Equipartition.olean Equipartition.lean
    LEAN_PATH=. lean Improved.lean

Checked with Lean 4.19.0. No sorry/admit/custom axioms. These lemmas refine
the original executable decision proof, but the new pruned sparse/bucketed
implementation, operation-count model and flow-skeleton analysis have not
yet been machine-checked end-to-end. Witness reconstruction still requires
provenance or decision self-reduction. No NetworkX production code changed.
