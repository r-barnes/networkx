# Exact equipartition follow-up

Standalone research prototypes; PR #1 is intentionally unchanged.

## Checked Lean 4.19.0

Run from this directory:

    lean -o Equipartition.olean Equipartition.lean
    LEAN_PATH=. lean Improved.lean
    LEAN_PATH=. lean -o Additive.olean Additive.lean
    LEAN_PATH=. lean IntegerRange.lean
    LEAN_PATH=. lean FlowBounds.lean

* Equipartition: fixed-window interval compression, decision equivalence,
  and binary search for minimum maximum absolute deviation on an integer lattice.
  Rational weights reduce to integers by common-denominator scaling.
* Additive: keeps one minimum-cost state per (cut count, open mass). The
  actual association-list compression preserves attainable witnesses and
  dominates all discarded states. The table has unique keys, and
  optimum_correct proves that any returned minimum is attained and no
  partition has a smaller cost. The closed_components theorem also connects
  the objective to the sum of the individual component penalties. Works for any nonnegative integer component
  penalty, including scaled absolute and squared deviation.
* IntegerRange: exact integer window decision, binary search on widths,
  and a separate, linear-in-W two-pointer sweep with soundness, completeness,
  and optimality theorems. The sweep assumes that [0,W] is feasible.
* FlowBounds: ordinary flow accumulation is modeled by nonnegative local
  sources; accumulated_total connects the modeled accumulated vertex weights
  to the total weight in the existing partition model. If each source is at
  most C, the total is at most C*n*(n+1)/2. C=1 covers unit flow accumulation.

Theorems use the rooted cut/keep fold model, not NetworkX's graph objects.
Lean verifies the algorithms and stated bounds in this model; the Python
implementation, graph encoding, bit complexity, and full hardness reductions
are not machine-verified. The Lean additive reference uses an association
list instead of Python's dictionary. Complexity bounds below concern Python
with expected constant-time dictionary operations and arithmetic operation
counts, not the Lean evaluation cost.

## Python reference

    python test_reference.py

The small dependency-free reference accepts the same root, ordered parent
mapping, and vertex weights as the PR's private rooted-weight helper. It
returns cut edges, compatible with the existing _sorted_parts function.
It assumes validated inputs (integer weights for range/additive objectives,
valid q, tree, nonnegative weights). The original helper converts noninteger
weights to floats; an exact rational wrapper must avoid that conversion.

- One width-window oracle uses sorting and span coalescence, dropping spans
  only if their lower endpoint exceeds the upper bound. Clamp lower to zero.
  Improved.lean proves the local aggregate span and amortization inequalities.
  The mathematical complexity of the sorting decision is O(n q log(q+1))
  arithmetic/comparisons and O(n+q^2) peak storage including candidates.
- Maximum deviation uses integer scaling (including exact dyadic floats) and
  binary search. It is polynomial in input bit length for rational weights.
- Integer range sweeps lower and upper endpoints monotonically, at most
  2(W+1) oracle calls. Unlike binary search on the range width, it does not
  need to enumerate all lower endpoints for every width.
- Both interval-based optimizers recover cuts by decision self-reduction,
  using at most n-1 extra oracle calls. This is intentionally simple, not
  the fastest witness strategy. The fixed-edge version has the same
  cut/keep recurrence with one transition disallowed, hence the same
  per-probe bounds (not separately machine-checked here).
- Absolute/squared deviation uses the same sparse dictionary DP. At state
  (k,x), keep the minimum closed cost. At the root minimize closed cost
  plus the open component's penalty. Shared backpointers return cut edges.
  At most q*(W+1) state keys are possible in one table. Across folds, the
  product of local state counts is bounded in total by O(q^2*(W+n)^2)
  using the square-potential argument on each vertex charge w_v+1.
  Without witnesses, live state is O(q*(W+n)); with shared backpointers
  the conservative bound is O(n*q*(W+n)) storage.

W is the sum of **accumulated vertex weights**. Unit local contributions
give W=O(n^2); bounded integer local contributions give W=O(C*n^2).
The integer range and additive algorithms are polynomial for those
cases (also for C polynomially bounded in n), not for general binary
integer weights of unbounded magnitude. The two additive objectives use
q*x-W to avoid division; multiplying all costs by a common positive
factor cannot alter the optimizer.

The exact general rational range problem remains open in this work. The
published MUP candidate-window argument is not a valid proof: consider
edges (1,0), (2,0), (3,2), (4,0), with weights [39,4,23,11,1] and q=4.
This satisfies the accumulation inequality. The optimal partition merges
0 and 4, giving weights [40,4,23,11] and range 36. Merging 2 and 3 gives
[39,4,34,1] and range 38. The published candidate enumeration does not
include [4,40]. The test checks all four possible partitions; this does
not imply NP-hardness for range minimization.

## Integration recommendation

Keep the already proposed greedy min-max and max-min routines unchanged.
In a later PR reuse root/parent ordering, input validation, cut-to-partition
conversion, and brute-force testing infrastructure. Initially expose only
node weights, since cut-edge weights would make the total (and mean)
partition-dependent. Avoid bundling optional bucketing/parametric search,
range heuristics, or witness optimizations into the first integration.
