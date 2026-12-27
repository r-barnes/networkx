# Hardness with genuine accumulated node weights

This strengthens HARDNESS.md for the clarified model: the graph is a
single-outlet D8 (also D4/D6) directed flow tree, with each node weight
w(v) satisfying w(v) >= sum of upstream parent weights. The objective
uses the **sum of node weights in each connected part**, counting
accumulated flow at each cell, not just local source contributions.

The earlier HARDNESS.md construction used independently assigned node
weights and did not enforce this additional condition. The construction
below does, even with strictly positive rational local contributions
c(v)=w(v)-sum_{u->v}w(u) in [1/2,3/2].

For variable-bit-precision rational contributions, exact minimization of
both total absolute deviation and sum of squared deviations is NP-hard
(the corresponding decision problems are NP-complete). Unit/integer
contributions are covered by the pseudo-polynomial DP in HARDNESS.md.

## Grid and parameters

Use the same explicit strict-steepest-descent elevations and strips as
HARDNESS.md section 2, but take m=2p, X=3(m+1) and H=100(m+1)^2.
Given a PARTITION input b_1,...,b_p with total C>0, append p zero items.

Let N be the number of cells in one anchor block and T the sum of its
accumulated node weights if every cell in that block has unit local
contribution. Since the anchor block has no upstream cells outside it,

    D4/D8:   N=3H,   T=(3H^2+7H)/2
    D6:      N=3H-1, T=(3H^2+5H-2)/2.

These formulas follow by counting ancestors inside the block, including
the node itself, for each local contribution. In D4/D8 the central
column at distance k above the bottom has k+1 ancestors, and a side
column has k+2. In D6 the central and right columns are as before, but
the left column omits k=0 and has k+1 ancestors for k>=1.

Set e=1 for D4/D8 and e=3 for D6. Define

    a0 = (N+e)/2
    delta_i = b_i/(8C)
    a_i = a0 + delta_i
    S = sum_i a_i = m*a0+1/8
    Q = sum_i a_i^2
    A = T+a0
    q = m+1.

As before, selecting some a_i with sum S/2 is equivalent to selecting
exactly p items with original b-sum C/2: each constant term is a0,
whereas the entire perturbation is just 1/8. The appended zeros pad
any PARTITION witness to p items.

## Assign local contributions, then compute actual accumulated weights

For noncentral block i, set every cell's local contribution to

    c_i = (A-a_i)/T = 1-delta_i/T.

The whole block then has total accumulated node weight A-a_i, and its
outlet has weight N*c_i.

For D4/D8 the stem is one cell, whose local contribution we set to

    s_i = 2*a_i-N*c_i.

For D6 the stem is two cells (the omitted left y=2 cell has contribution
1, the row-1 center has contribution s_i). The sum of their accumulated
weights is N*c_i+2+s_i, so set

    s_i = 2*a_i-N*c_i-2.

In both cases s_i=1+(2+N/T)*delta_i. With delta_i<=1/8 and H>=900,
all these contributions lie in [1/2,3/2].

Give every other non-anchor cell local contribution 1.
The central block j=0 will have constant local contribution c0 to be
chosen. Let B(c0) be the sum of actual accumulated node weights of the
backbone cells, excluding all noncentral stems and all blocks. Increasing
c0 by one increases the central block outlet by N; this flows through
the center row-1 connector and the two row-0 nodes at x=1 and x=0,
so

    B(c0)=B0+3*N*c0,

where B0 is the computable backbone sum with hypothetical c0=0.
Set

    c0 = (A-S-B0)/(T+3*N).

This guarantees that the central block mass is T*c0=A-S-B(c0).
The whole graph then has mass

    B(c0) + T*c0 + sum_i[(A-a_i)+2*a_i] = (m+1)*A.

Thus A really is the mean component weight for q pieces.

### Bounds

For c0=0 all top inputs to the row-0 channel have accumulated weight
at most 3H+3. Row-0 weights increase downstream by one local unit plus
the row-1 upstream weight. Consequently

    B0 <= 4H X^2 + H = 36H(m+1)^2+H
    B(c0) <= B0+9H (if c0<=1).

Here the extra H covers side row-1 and the central connector cells.
Also T >= 3H^2/2, S<=2Hm, and max_i a_i<=2H.
With H=100(m+1)^2, these bounds prove

    1/2 <= c0 <= 1
    A/3 > S
    A > 2S+B(c0)+max_i a_i.

For the first lower bound use
S+B0+3N/2 <= T/2; the upper bound follows from A-S<T (m>=2).
All actual local contributions, without exception, are therefore in
[1/2,3/2]. Their accumulated node weights satisfy the desired inequality
by construction (indeed strict inequality at every node).

## Reduction correctness

Any cut strictly inside an anchor block detaches a proper upstream
subtree whose total accumulated node weight is at most 2A/3. For D4/D8
the largest such branch has unit-source total H(H+1)/2; for D6 the larger
middle-upstream subtree includes upper left-column cells and has unit
total H(H-1)-1. Both are <=2T/3, and multiplying by c_i<=A/T
(or by c0<=1) preserves the stated bound. Any subsequent cuts inside
that detached subtree only reduce the individual part weights.

Such a cut would force some part's deviation to be at least A/3>S,
violating either the threshold S for L1 or threshold Q<=S^2 for squared
deviation. D6's extra stem cell cannot be cut off either, since its
weight is one. Consequently every anchor block and each two-cell D6
stem must remain intact in a solution meeting a threshold.

Two blocks cannot belong to one component: even the lightest possible
pair (central plus one noncentral) has combined weight at least
2A-S-B(c0)-max_i a_i>A+S. Thus each of the q components contains exactly
one intact block.

Every noncentral component either excludes its stem (then it consists
only of its block and weighs A-a_i), or includes its stem (then its
weight is at least A+a_i). Its absolute deviation is at least a_i.
Because every node weight is positive, equality in the second case
forces that component to contain precisely the block and its stem.
The sum and sum-of-squares lower bounds across all noncentral components
are S and Q, respectively.

Meeting either threshold forces equality for every noncentral component
and zero central deviation. All backbone cells must then be assigned to
the central component; so must every stem not assigned to its own block.
The central weight is

    T*c0+B(c0)+2*sum_{i in I}a_i = A-S+2*sum_{i in I}a_i,

and equals A iff sum_{i in I}a_i=S/2, equivalent to the original
PARTITION instance. Conversely a PARTITION witness specifies one cut
per noncentral arm and attains both thresholds.

The grid has O(p^3) vertices, and exact rational elevations and local
contributions have polynomial bit length. The decision problems are in
NP (a partition's costs and accumulation can be checked exactly in
polynomial bit time), completing the proof.

## Scope and checking

The explicit strict-steepest elevations are the same as HARDNESS.md, so
its geometry proof applies at every H. The companion
accumulated_hardness_check.py verifies the accumulation identities,
source bounds, block rigidity inequalities, and normalized subset
condition using exact rational arithmetic for 9 sample constructions
(D4/D6/D8 and three PARTITION instances, up to 102,942 cells).

No Lean verification of this reduction has been done. The checker is
not a replacement for the general mathematical proof above.

If source contributions are unit or bounded integers, accumulated node
weights are integers at most O(n), and their sum is O(n^2). The exact
minimum-cost dynamic program in HARDNESS.md is polynomial for both
objectives in that case. For arbitrary rational source contributions
the above proof excludes a general polynomial exact algorithm unless
P=NP, even though both accumulation geometry and local source magnitudes
are highly restricted. Max absolute deviation remains polynomial as
proved previously.
