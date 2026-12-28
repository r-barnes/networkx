# Hundred-million and billion-cell flow equipartition

This is an optional research raster backend, not a change to NetworkX
PR #1. The earlier exact/approximate algorithms and Lean proofs are
retained unchanged. All code is dependency-free except a C++17 compiler
for preprocessing, and uses the existing Python skeleton solvers.

## Files and commands

    g++ -O3 -std=c++17 -Wall -Wextra raster_accum.cpp -o raster_accum
    python test_raster_flow.py
    lean TileFlow.lean
    python benchmark_raster.py 10000 100 --all
    python benchmark_raster.py 31623 100 --all --tile 512 --labels

The benchmark generates a strict-steepest single-outlet D8 synthetic
depression-free DEM, using z(r,c)=r+c+0.45*noise. Only the north, west
and northwest neighbors can win the steepest-descent comparison:
other downhill diagonals have slope at most 0.45/sqrt(2), versus
north/west at least 0.55 where available. It stores just the directions.
Directions are encoded 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW,
8=outlet. Arbitrary valid D8 trees are accepted, not just monotone
synthetic ones; invalid directions/disconnected cycles fail validation.
NoData, multiple outlets, D6 geometry, georeferencing and GeoTIFF I/O
are not implemented in this prototype.

Native commands:

    ./raster_accum generate ROWS COLS DIRECTIONS
    ./raster_accum accumulate ROWS COLS DIRECTIONS TOTALS SCRATCH
    ./raster_accum tiled ROWS COLS DIRECTIONS TOTALS TILE_SIDE [LOCAL_UINT32]
    ./raster_accum label ROWS COLS DIRECTIONS CUT_ROOTS LABELS ROOT

Output files must be new. All binary arrays are native endian, row-major.
The optional source raster is unsigned 32-bit integer local contributions.
Without it, every cell contributes one. The stackless accumulator is unit
only; the tiled accumulator supports both. It checks a conservative
64-bit mass bound n*sum(local) before weighted accumulation; a case with
that bound overflowing is rejected even if its true mass would fit.
Unit-source totals fit uint64 for the supported n<=UINT32_MAX.
A failed run may leave incomplete output files; do not use them.
The benchmark removes temporary files on normal completion.

The tiled or stackless accumulator emits root index, number of cells,
total accumulated mass W, and largest accumulated node weight (the
outlet). RasterFlowTree consumes those validated arrays and metadata.
The direction and total arrays are memory-mapped read-only. Children
are found by inspecting at most eight neighboring cells; no stored
parent, child adjacency or NetworkX node objects.

The label command consumes one cut child index per line, in desired label
order. The outlet component is 0 and the others are 1..q-1. It produces
uint8 labels for q<=256, uint16 for q<=65536, otherwise uint32. The
result is a full partition raster, not just the cut list.

## Relationship to Barnes (2017)

The tiling/outline-graph decomposition is the same basic approach as Richard
Barnes (2017), ["Parallel non-divergent flow accumulation for trillion cell
digital elevation models on desktops or clusters"](https://doi.org/10.1016/j.envsoft.2017.02.022),
*Environmental Modelling & Software* 92, 202–212. That paper computes local
tile accumulation, links tile perimeter cells, solves the global perimeter
flow graph, and propagates the resulting offsets back through each tile.
It already demonstrated ordinary accumulation on two trillion cells.
The present prototype independently re-derived this architecture; it is not
a new general-purpose tiled flow-accumulation algorithm.

The application-specific extension here is to propagate the pair (a,B),
where B is the sum of accumulated vertex weights over an upstream subtree,
rather than a alone. Boundary links also retain the path length so their
transfer is (a,B) -> (a,B+length*a). This provides the exact subtree totals
required for equipartition, in the same tile/outline architecture. The
extension is serial in the current prototype, unlike the published
MPI implementation; no novelty or performance priority over related
accumulation methods is claimed.

## Exact tiled accumulation

Let a(v) be ordinary accumulated flow and B(v) the sum of accumulated
node weights in the full upstream subtree of v:

    a(v) = c(v) + sum a(u)
    B(v) = a(v) + sum B(u)

Both sums run over immediate upstream donors. These are linear
recurrences in the pair (a,B).

For any contribution entering a tile, following l cells through the
tile (inclusive of the entry and final cell) transports its pair as

    T_l(a,B) = (a, B + l*a).

T_l distributes over pair addition, and T_k composed with T_l is
T_(k+l). TileFlow.lean checks those identities, path iteration,
and superposition at a confluence. This is not a complete
machine-checked proof of the C++ implementation.

Partition the raster into b-by-b tiles. A portal is an outgoing
boundary cell, or the global outlet.

1. Independently solve each tile ignoring outside inflow, computing
   the baseline (a,B) at every portal. Reverse local topological order
   gives the downstream portal and path length for every boundary entry.
2. Connect each outgoing portal to the next downstream portal, carrying
   the inclusive path length in the receiving tile. The portal graph is
   acyclic for a valid flow tree because its edges follow actual
   downstream paths. Confluences are linear, so ordinary topological
   propagation of the transfer pairs computes each portal's exact
   global (a,B).
3. Rerun each tile with the now-known incoming global pairs, and write
   each cell's B to the mapped output file.

The portal graph has O(n/b) vertices on D8 rasters (only tile boundary
cells can be outgoing portals). Local state is O(b^2), while the portal
graph and its queue are O(n/b). Arithmetic work is O(n), expected
constant-time hash-map operations assumed. The mmap file cache is
separate from algorithmic working state; resident memory depends on
the operating system. Tiles are currently processed sequentially;
portal discovery and final expansion admit parallel tile processing.

Unlike generic stackless traversal, tiled preprocessing performs
spatially local work and avoids random disk accesses at every vertex.
The original stackless version remains useful on smaller in-memory
datasets. The output is an 8-byte-per-cell exact B array, and directions
are one byte per cell. For a billion cells this is about 9 GB of disk;
optional labels add 1 GB for up to 256 parts. The unit stackless version
additionally uses 4 GB of temporary mapped counts; the tiled version
does not need that full-cell count array.

Further reductions (tile-local output compression, disk-backed portals,
tile-aware label expansion, parallel scheduling) are possible but
not needed for the initial implementation. The exact DP still has its
earlier skeleton-size/q-dependent worst cases; a universal billion-cell
running time is not promised.

## Verification

320 small-raster optimizer comparisons against the original compact
backend, including arbitrary random-root D8 trees. Each generated
tree's parent/children and full totals were compared exactly. Tiled
outputs for tile sides 1,2,3,8 were compared byte-for-byte with the
stackless output. Weighted tiled totals (random integer local sources)
were checked against CompactFlowTree. The output label raster was
checked cell-by-cell; disconnected cycle rejection was tested.

## Measured 100M-cell result

100,000,000 cells, q=100, unit-source synthetic D8. Stackless native
preprocessing (single run):

| Stage | Time |
|---|---:|
| Routing | 1.39 s |
| Accumulation | 5.76 s |
| Exact maximum deviation | 15.46 s |
| Exact range | 24.90 s |
| Exact total absolute deviation | 15.49 s |
| Exact squared deviation | 20.87 s |

Peak Python RSS 599 MiB; native child peak RSS 1,241 MiB (including
mapped pages). Each optimizer returns 99 cut edges, not Python vertex
sets. All results are exact on the represented integer weights.

At 1,000,014,129 cells (31623 by 31623), the generic stackless attempt
was stopped after disk thrashing. The tiled algorithm with 512-side
tiles completed routing in 15.48 s and accumulation in 81.48 s,
with 3,852,793 portals and W=21,086,950,797,232. These are synthetic
single-run benchmarks, not guarantees for real terrain.

The billion-cell exact maximum deviation solve completed in 57.19 s,
and exact range in 85.48 s. Both use the tiled output, without a
materialized graph. These were measured before adding the optional
bounded child-neighbor cache (131,072 entries by default), which
avoids repeated D8 neighbor enumeration on shared probe skeletons.

## Applying to an existing direction raster

For an already flow-corrected raster with the byte direction encoding above:

    ./raster_accum tiled ROWS COLS flow.bin totals.bin 512 > metadata.txt
    python partition_raster.py ROWS COLS flow.bin totals.bin metadata.txt 100 maxdev cuts.txt --labels partition.bin

The command accepts objectives maxdev, range, L1 and squared.
An optional --epsilon selects the previously documented relative
approximation schemes for range/L1/squared; the default is exact.
The CLI checks the metadata cell count/root mass, returns cut roots and
can run the native labeling pass. All four CLI paths and their output
labels were smoke-tested on a 10x10 raster.

## Completed billion-cell run

All four exact solvers and the final full raster-label export completed
on the same 1,000,014,129-cell input, q=100, with tile side 512.

| Stage | Time |
|---|---:|
| Routing | 15.48 s |
| Tiled accumulation | 81.48 s |
| Exact maximum absolute deviation | 57.19 s |
| Exact range minimization | 85.48 s |
| Exact total absolute deviation | 55.44 s |
| Exact squared deviations | 84.95 s |
| Full uint8 partition label raster (squared-optimal) | 25.55 s |

Peak Python RSS 2,374.86 MiB; native child peak RSS 5,988.98 MiB
(including mapped pages). The completed label file was 1,000,014,129
bytes. Each optimization returned 99 cut edges. The native process
peaks and Python process peaks did not occur concurrently, except for
the Python process waiting for labeling. All large benchmark arrays
were temporary and deleted automatically after the run.

Each time is a measured single run on this synthetic DEM, before
the optional cache and weighted-input extension; real DEMs, larger
q, different tile sizes and slower disks need independent benchmarks.
