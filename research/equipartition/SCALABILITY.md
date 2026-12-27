# Scaling exact equipartition to DEM-sized flow trees

This is additional research code, separate from PR #1. All four objective
functions return actual cut edges. The general rational range problem has
an exact algorithm here, but its worst-case bit complexity is still
unresolved (the integer lattice branch-and-bound is pseudo-polynomial).
All approximate algorithms require an explicit epsilon; exact is the default.

## Exact interval solver

`scalable.WindowTree` precomputes each rooted subtree's total accumulated
vertex weight B_v. For a probe [L,U], a subtree with B_v < L cannot
contain a closed component and cannot be detached. Contract it into its
parent. This requires only visiting the remaining skeleton (bounded
degree on D4/D6/D8). Its new node weight is B_v minus the sum of B_c
over retained children. Contraction is exact (Scalability.contract_small).

At any processed stage of total B with k closed parts and open mass x:

    (q-k)L - (W-B) <= x <= (q-k)U - (W-B).

The nonnegative open mass must also be <= U. Discard spans wholly outside
this interval. Do not clip retained spans. Correctness follows in both
directions: an actual feasible partition's state is still covered at
every stage; and pruning only removes candidates from the original
sound interval recurrence.

Retain tables only on the final witness probe. Trace cut/keep transitions
directly, avoiding n-1 extra oracle calls. The key is that fixed-width
window equivalence extends to all *wider* window queries. Given a child
span [b,c] whose sum with a parent span intersects query [l,u], first
retrieve an actual parent mass x in [l-c,u-b]. Then retrieve an actual
child mass in [l-x,u-x]. Both queries have width at least the original
window width. Cut transitions recover two independent goals. Iterative
traceback avoids recursion depth limits. The Lean files check contraction
and the wide-query lemmas, not the complete optimized Python traceback.

For max deviation, start with the scaled largest vertex weight as the
upper trial, growing only if needed, rather than immediately probing
huge windows from total W. A lower bound is max(0,w_max-A).
For large q or a heavy vertex, optionally compute the greedy extreme
bounds first, use their partitions as incumbents, and search outward
from the rigorous lower bound before bisecting. Only two residues
modulo q can occur on the q-scaled deviation lattice, so skip all
other lattice points (Scalability.deviation_residue). This heuristic
choice of when to precompute both greedy bounds is not a public API.
If M>=2A, max deviation is exactly minmax: its witness has no negative
deviation above M-A, and any partition has a part >=M.
Scalability.heavy_minmax_upper/lower check the inequalities.
Windows with L=0 or U>=W use the corresponding existing greedy oracle.

Preprocessing O(n); a probe on s skeleton vertices uses
O(s q log(q+1)) arithmetic/comparisons with sorting (the prior proof
applies to the contracted tree). Additional live candidate storage
O(s+q^2); final witness tables O(sq). Traceback scans at most the
same count/interval pairs already considered by the final probe.
The exact lattice search uses a number of probes logarithmic in the
scaled weight bound (linear in its bit length). No dependence on raster length in individual
query costs beyond the skeleton and preprocessing.

## Range search

Reuse the existing PR's minmax M and maxmin m algorithms. The greedy
probes can themselves skip complete subtrees that are too small to
require internal cuts. The max-deviation solution provides another
incumbent and the exact value D. Consequently:

    max(M-m, D) <= range_opt <= min(greedy ranges, 2D).

Here D is unscaled; for integer weights use ceil(D) as a range lower
bound. For a proposed improvement R=B-1 where B is the current best
integer range, candidate lower endpoints lie in [M-R,m].
They must also satisfy L<=A-D or L>=A+D-R.

Search a lower-endpoint interval [a,b] by querying the enclosing window
[a,b+R]. If it is infeasible, all candidate width-R windows in the
interval are infeasible. Otherwise retrieve a witness, improve the
incumbent if possible, and subdivide. When a singleton lower endpoint
is reached, binary-search the minimal feasible upper endpoint before
discarding it. A single improving witness is not enough to exhaust
a singleton. This last step is essential for exactness.

This works on exact rational inputs after common-denominator scaling
(including floats interpreted as exact dyadics). It is a practical exact
branch-and-bound, not a polynomial-bit-time resolution of the general
range problem. The integer number of lower endpoints can be O(W).

Optional (1+epsilon) range approximation:
Let b0 be the initial incumbent (<=2D), and LB the proved lower bound.
Grid the lower endpoints starting at max(0,M-b0), with integer spacing
s=max(1,floor(epsilon*LB)). Any optimal lower endpoint can be rounded
down to a grid point by <s, leaving its upper endpoint feasible.
Thus the optimum on the grid has range <= R*+s-1 <= (1+epsilon)R*.
The search may also return an even better off-grid witness.
If the incumbent is <=(1+epsilon)LB, it can stop immediately.
There are O(1/epsilon) grid points since b0<=2D<=2LB. Together with
polynomial greedy/maximum-deviation probes and singleton upper searches,
this is a fully polynomial relative approximation scheme for arbitrary
nonnegative rational weights. Approximation.grid_window proves the
rounding/feasibility step. Worst-case exact range complexity remains open.

## Additive objectives

`additive_fast.py` uses the existing cut/keep recurrence with a feasible
incumbent from exact maximum deviation. It prunes states that cannot
strictly improve this incumbent. The incumbent is returned if no better
state survives. For L1 use the sum of positive deviations rather than
absolute deviations (the latter is exactly twice the former).

Let the closed components have signed scaled deviation sum
S=q(B-x)-kW; r=q-k are the remaining parts. L1 overflow for the unfinished
parts is at least max(0,-S,qx-W). Squared error is at least S^2/r, with a
stronger bound if the open mass is already above the unconstrained optimum:
d0^2+(S+d0)^2/(r-1), d0=qx-W, when r>1 and r*d0>-S. These follow from
mass conservation and convexity/Cauchy-Schwarz. Also each component's
deviation is bounded by the incumbent E (for L1 overflow), or
sqrt(E*(q-1)/q) (for squared error, from zero-sum deviations). This can
force subtree contraction as above.

Cut transitions depend only on the cheapest way to close a given count
of child parts. Precompute this once for each count.

Two exact state reductions:
* L1: a state with closed cost c and open mass x dominates a state
  (a,y) of the same count if c<=a and c+qx<=a+qy. Future additions t
  cannot reverse c+max(0,q(x+t)-W)<=a+max(0,q(y+t)-W).
  Sort by mass and make two Pareto sweeps. See Dominance.l1_dominance.
* Squared: after the same future mass t is added, a state with
  closed cost c and d=qx-W has eventual cost
  c+(d+qt)^2 = (qt)^2+2qdt+(c+d^2).
  The common quadratic term is irrelevant. Keep only the lower envelope
  of lines in t over the feasible continuation interval. The line
  intersections are exact integer ceilings; a hull scan after sorting
  takes linear time. Dominance.squared_line, squared_dominance,
  line_crossing and line_before verify the algebra.
  Both dominance arguments compare partitions of identical closed count;
  any future cut/keep decisions can be retained. The substituted outcome
  has no greater objective, hence if it improves the incumbent it still
  satisfies all incumbent-derived component bounds.

Optional L1 shortcut when no positive minimum component bound is known:
if total subtree B<=A, all closed parts have zero overflow. For a fixed
k, minimize the root open mass by cutting the k largest immediate
branches, or all of them and any additional internal cuts if k exceeds
degree. A cut deeper in a branch removes at most the mass of the whole
branch, and at most k branches can be affected. The minimum open mass
dominates every other state of count k. The shortcut avoids evaluating all
vertices in these small terminal subtrees. The table count is capped by
the number of available edges (counted only to q-1); reconstruction is lazy.
This combinatorial shortcut has a mathematical proof as above and is
exhaustively tested, not separately Lean-verified.

The exact algorithms still have pseudo-polynomial worst-case bounds.
Dominance/envelope sizes can be large on adversarial trees.

## Rounding subtree totals instead of node weights

This gives a fully polynomial approximation scheme for both additive
objectives, for arbitrary exact rational weights. Scale rational grid
spacing to an integer d for the Lean model.

Given exact subtree mass B_v and spacing delta>0, set

    B'_v=floor(B_v/delta)
    w'_v=B'_v-sum(B'_c for child c).

All rounded node weights are nonnegative (floor is superadditive on
nonnegative inputs). A component with root v and cut child-root set C
has original weight B_v-sum B_c and rounded weight B'_v-sum B'_c.
Let e_v=B_v-delta*B'_v in [0,delta). The component error is
-e_v+sum(e_c). Across a q-partition each of q component roots and q-1
cut child endpoints is counted once, so

    sum |original part weight - delta*rounded part weight|
        <= (2q-1)*delta.

The change in total weight is <delta, so the sum of errors in
mean-centered part deviations is <=2q*delta, independent of n.
Approximation.rounded_total, rounded_nonnegative and partition_error
check the recurrence and error bound in Lean.

Obtain D, the exact optimum maximum deviation. If D=0, the partition is
optimal for all four objectives. Otherwise let epsilon be in (0,1].
For L1 use delta=epsilon*D/(4q); the rounded optimum transfers back
with cost <= OPT+4q*delta <= (1+epsilon)OPT.
For squared loss use delta=epsilon*D/(12q). The L2 norm error is no
larger than the L1 error, so the transferred L2 norm is <=
OPT_norm+4q*delta <= (1+epsilon/3)*OPT_norm. Squaring gives
<= (1+epsilon)OPT_squared. Lean checks the L1 transfer and the last
factor inequality; a full machine-checked FPTAS cost proof is still
not provided.

Magnitude-independent state bound: the rounded max-deviation witness
has L1 cost O(qD/delta+q), and L2 norm O(sqrt(q)D/delta+q), in grid units.
For fixed cut count, conservation constrains the open mass to a band
of width O(qD/delta+q*sqrt(q))=O(q^2/epsilon) using the incumbent and
Cauchy-Schwarz. Thus O(q^3/epsilon) possible integer states per stage,
and the direct join takes O(q^6/epsilon^2) per fold, apart from
polynomial bit arithmetic/sorting. This is conservative, not a
prediction of practical speed. If integer inputs already have a finer
lattice than delta, solving directly also satisfies the state bound.
The exact L1/L2 optima are still NP-hard for arbitrary rational weights.

## Compact raster-oriented backend

`compact_flow.py` stores one parent index per cell, first-child and
next-sibling indices, and unsigned 64-bit subtree totals. It derives
ordinary accumulated vertex weights from local sources in a single
reverse topological pass. No Python graph object per cell. Signed 32-bit
indices and 64-bit totals are a deliberate prototype restriction;
overflow raises rather than silently corrupting the result.
Persistent arrays use 20 bytes/cell. Temporary topological order and
accumulation arrays bring array storage to about 32 bytes/cell during
setup. The solvers reuse the same skeleton DP code; scaling and rounded
totals use lazy integer views, not a second full-size array.
A production raster backend could use implicit neighbor pointers, memory
mapping or tiled storage, but this prototype is not out-of-core.

## Checks and benchmarks

Run from this directory with Lean 4.19.0:

    lean -o Equipartition.olean Equipartition.lean
    LEAN_PATH=. lean -o Improved.olean Improved.lean
    LEAN_PATH=. lean -o Additive.olean Additive.lean
    LEAN_PATH=. lean -o FlowBounds.olean FlowBounds.lean
    LEAN_PATH=. lean -o IntegerRange.olean IntegerRange.lean
    LEAN_PATH=. lean -o Scalability.olean Scalability.lean
    LEAN_PATH=. lean -o Approximation.olean Approximation.lean
    LEAN_PATH=. lean Dominance.lean

No sorry/admit/custom axioms. Tests:

    python test_reference.py
    python test_scalable.py
    python test_additive_fast.py
    python benchmark_compact.py 1000 100
    python benchmark_compact.py 3162 100 --all

The optimized tests include 7,321 window/range comparisons and 73,040
additive/envelope comparisons (11,040 whole-partition comparisons,
62,000 individual continuation checks), including rational range and
approximation guarantees and a published range counterexample.
The Python programs are tested, not machine-verified in full.

Single-run timings, Python, synthetic inputs. These are not worst-case
bounds, nor results on real DEMs with complex drainage. Times exclude
routing and accumulation unless stated. For strictly D8 steepest routing,
the synthetic depression-free DEM z(r,c)=r+c+0.45*noise was routed to the
steepest downslope D8 neighbor. All cell source weights are one.

| Grid | q | Max deviation | Range | L1 | Squared |
|---|---:|---:|---:|---:|---:|
| D8, 99,856 | 50 | 0.15s | 0.61s | 1.34s | 0.27s |
| D8, 1,000,000 | 100 | 1.02s | 3.52s | 13.30s | 2.22s |
| D4-neighbor random monotone, 99,856 | 50 | 0.32s | 1.65s | 2.02s | 2.80s |

The D8 dictionary timings predate the small-subtree L1 shortcut and lazy
total views. The D4-neighbor routing is not asserted to be a strict
steepest-descent realization. It is a more branching stress case.
The 1M D4 additive stress case exceeded 45s before small-subtree shortcut;
no general promise of near-linear time for these objectives.

The compact max-deviation benchmark measured:

| cells | q | routing | accumulation/setup | exact solve | peak RSS |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 100 | 0.62s | 1.00s | 0.34s | 38.5 MiB |
| 9,998,244 | 100 | 6.24s | 8.78s | 0.67s | 313.2 MiB |

Timings exclude converting cut edges to full Python node sets; for a
large raster, prefer partition labels in an array. All these are research
prototypes, not changes to NetworkX's public API or production claims.

A separate compact run on the same 9,998,244-cell D8 DEM and q=100,
reusing a single tree for all four exact optimizers, measured:

| routing | accumulation/setup | max deviation | range | L1 | squared | peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 6.99s | 9.48s | 0.99s | 5.21s | 0.93s | 1.28s | 313.5 MiB |

For L1 the skeleton contained 5,260 vertices, peak retained table 42
states; for squared it contained 4,711 vertices, peak 97 states.
The exact range used 126 window probes. On the more branching 1M
D4-neighbor tree, the new L1 shortcut completed in 32.04s, with
15,620 skeleton vertices, peak table 12,467 states and 14.16M
transitions. The same shortcut reduced 1M D8 dictionary L1 to 1.47s.
These are one-off actual timings, not statistical performance estimates.

A 1M-cell D8 stress run with q=1000 took 12.63s for exact max deviation
after greedy bounds and residue-lattice search were added (146.5 MiB
peak RSS). The prior version took 29.38s; the original broad search
did not complete under 60s. The other exact objectives at q=1000 have
not been timed to completion. The table above uses the code version
immediately before this final search improvement.
