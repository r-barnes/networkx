# Hardness of L1 and squared-deviation objectives on flow trees

For either objective

    L1 = sum_i |W_i-A|
    L2^2 = sum_i (W_i-A)^2

(where A is the fixed mean W/q), the decision problem is NP-complete on
single-outlet D4, D6, and D8 flow trees even on a complete rectangular
(axial-coordinate parallelogram for D6) grid, with rational cell weights
in [1/2,3/2]. The construction below works for strict steepest downslope
routing, not just prescribed local directions. This is NP-hardness in the
variable-bit-precision model, via PARTITION; it does not claim strong
NP-hardness for bounded integers.

## 1. A balanced-cardinality PARTITION input

Let the positive integer input to PARTITION be b_1,...,b_p with total C>0.
Append p zero items to make m=2p items. Define

    a_i = 1/2 + b_i/(4C),    S = sum_i a_i = p+1/4.

All a_i are in [1/2,3/4]. A subset of the a_i sums to S/2 iff it contains
exactly p items and the corresponding original b_i sum to C/2. Indeed the
perturbation sum is between 0 and 1/4, and S/2=p/2+1/8; any other cardinality
differs by at least 1/2 in its constant term. Zeros let us pad any
PARTITION witness to p items.

## 2. Grid and strict flow directions

Take H=10(m+1), A=3H, q=m+1 and width X=3(m+1).
The grid coordinates are x=0,...,X-1 and y=0,...,H+1. For D6 use axial
neighbors (+/-1,0),(0,+/-1),(1,-1),(-1,1), at equal physical distance.
For D4 use the four orthogonal neighbors and for D8 add the four diagonals
at distance sqrt(2).

Use the following elevation, with epsilon=1/(100X), so the horizontal
perturbation across the entire grid is less than 0.01:

    z(x,0) = epsilon*x
    z(x,1) = 1+epsilon*x       when x mod 3 = 1
             20+epsilon*x      otherwise
    z(x,y) = 2+20(y-2)+delta(x mod 3)+epsilon*x  when y>=2
    delta(0)=5, delta(1)=0, delta(2)=4.

The outlet is (0,0). For all stencils, the bottom row drains left and row
1 drains vertically down. In D4 and D8, the bottom row of each three-column
strip's upper block (y=2) drains horizontally toward its middle column,
which drains vertically to row 1. Every cell above y=2 drains vertically
down. In D6, the left column instead drains diagonally down-right;
otherwise directions are the same.

These directions are strict steepest descent:
* Row 0 has only the left neighbor downhill; row 1 has its vertically
  adjacent row-0 cell as steepest (any lower diagonal is further away in
  D8, and the D6 diagonal down-right is slightly higher).
* At y=2 the center drains to its row-1 stem. Side cells have horizontal
  drops 4 or 5 toward the center. In D4/D8 the diagonal to the lower stem
  cannot beat this slope, since (4+1+0.01)/sqrt(2)<4 and
  (5+1+0.01)/sqrt(2)<5. Row-1 side cells are above the y=2 side cells.
  In D6 the left cell sees the stem diagonally at equal distance, so
  chooses it instead; the right cell does not see it and chooses the
  center. A neighboring strip's side cell cannot beat these choices.
* Above y=2 the 20-unit vertical drop beats horizontal offsets at most
  5.01. In D8 even a diagonal drop 25.01 has slope <20. In D6 the
  left column sees the lower center of the preceding row diagonally,
  while the center sees the higher right column and the right column
  sees the higher left column of the next strip; thus the specified
  directions are unique.

No artificial pits, inactive cells or arbitrary tie breaks are required.
The tree has O(m^2) vertices. The companion Python checker validates exact
rational slopes (squared slopes for D8) and block-mass constraints for
several sizes; the inequalities above establish the general construction.

## 3. Rigid blocks, stems, and backbone

Index the width-three strips j=0,...,m.

In D4/D8, the anchor block of strip j consists of all 3H cells at y>=2.
In D6, omit the left cell at y=2, leaving 3H-1 cells. Each block is connected
and attaches to the rest of the tree at a single edge.

For j>=1, the stem consists of the middle cell of row 1, plus the omitted
left cell at y=2 in D6. Set total stem weight to 2a_j, distributed equally;
these weights are [1,1.5] in D4/D8 and [.5,.75] in D6.

The backbone consists of all remaining cells outside the blocks and stems.
It is connected and every backbone cell has weight 1. Its mass B is
5(m+1)+1 in D4/D8 or 5(m+1)+2 in D6.

Distribute each following block mass uniformly across its cells:

    central block j=0: A-S-B
    block j>=1:         A-a_j.

All block cell weights lie in [1/2,3/2] because A=30(m+1) and
B+S < 7(m+1). The entire grid's mass is

    B+(A-S-B)+sum_j (2a_j+A-a_j) = (m+1)A,

so A is exactly the mean for q=m+1.

The block is rigid in any solution achieving either of the thresholds
below. A cut strictly inside a block detaches a subtree of mass at most
2A/3: in D4/D8 the largest such subtree is at most H cells; in D6 the
middle upward branch absorbs the upper left column and has at most 2H-3
cells. Any other cuts inside the detached subtree can only make the
resulting components smaller. Such a component has deviation >=A/3>S.
For L1 threshold S or squared threshold Q=sum a_j^2<=S^2, this by itself
exceeds the threshold. Similarly, cutting off D6's extra stem cell
isolates a component of weight a_j and deviation A-a_j>S.

No low-objective partition can put two intact blocks in one component:
even the central block plus a noncentral one has weight >=2A-S-B-3/4
and deviation >S, since A>2S+B+3/4. There are exactly q blocks and q
components, so each component has exactly one block.

## 4. The objectives

A noncentral component either cuts the edge to its stem, giving block
weight A-a_j and deviation a_j, or includes its entire stem, giving
weight at least A+a_j and deviation at least a_j. All cell weights are
strictly positive. Equality in the latter case implies that no other
cells are included.

Thus the total absolute deviation is at least S, and the sum of squared
deviations is at least Q=sum a_j^2. To reach either threshold, every
noncentral deviation must be exactly a_j and the central deviation must
be zero. Every backbone cell must be in the central component (it would
otherwise increase a noncentral deviation). Every stem cut away from its
own block must also be in the central component (all other components are
at their lower bounds).

The central component's weight is consequently

    A-S + 2 sum_{j : stem belongs to central component} a_j.

It is exactly A iff the selected a_j sum to S/2, equivalent to the input
PARTITION decision as shown in section 1.

Conversely, for any such subset, choose one cut per arm: cut the
block-stem edge for selected arms, and the stem-backbone edge for the
rest. Every noncentral component has deviation a_j and the central
component equals A, achieving both thresholds.

The construction uses polynomially many cells, rational numbers of
polynomial bit length and a simple exact elevation. Verifying a proposed
partition and either objective is polynomial time. This proves
NP-completeness for both decision problems and NP-hardness of exact
optimization, in each flow stencil.

## 5. What is polynomial

For nonnegative integer weights with total W, use an ordinary rooted-tree
DP keyed by (k,x), the number of closed components and the integer weight
of the open component. Store the minimum total closed-component cost.
Keeping an edge adds open weights and costs. Cutting an edge closes the
child component and adds phi(x), where phi(x)=|q*x-W| for L1, or
(q*x-W)^2 for squared deviation. At the root close the final component
and require q-1 previous closures. Divide the optimum cost by q or q^2.

A direct convolution is pseudo-polynomial. More specifically, define
a stage's positive mass as its integer weight plus number of vertices.
Each child-fold product of state counts costs at most O(q^2 B1 B2) for
the two positive masses B1,B2; summing pair products across folds gives
O(q^2(W+n)^2) operations. The live tables can be kept in O(q(W+n))
space if no witness history is retained. There are standard tradeoffs
for retrieving cuts. For unit weights or bounded integer weights this
is polynomial in n and q; if weights are integer flow accumulation
values of unit contributions, total W<=n^2, also polynomial.

Bounded rational magnitudes alone do not imply the same result because
their common denominator may have exponentially large numeric value.
Fixed quantization in a bounded physical range does make the integer
DP polynomial, though a fine grid (e.g. all binary64 values in [0.5,1.5]
are multiples of 2^-53) can make this bound useless in practice.
Rounding to a coarser lattice is an approximation to the original
objective, not an exact algorithm in the variable-precision model.

This contrasts with the L-infinity objective in issue #2, which has a
polynomial-time exact algorithm independent of the numeric magnitude
or precision in the arithmetic model.

Verification scope: the reduction here is an explicit mathematical proof;
flow_hardness_check.py checks its geometry/mass invariants at sample sizes
using exact rational arithmetic, not a proof for all sizes. No new Lean
formalization of the reduction or NP-completeness claim is included.
