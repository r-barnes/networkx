"""Partition an already accumulated single-outlet D8 raster."""
import argparse
from pathlib import Path
import subprocess

from raster_flow import RasterFlowTree
from scalable import _maxdev_cuts, _range_tree, _part_weights
from additive_fast import _additive_tree


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=int)
    p.add_argument("cols", type=int)
    p.add_argument("directions")
    p.add_argument("totals")
    p.add_argument("metadata", help="one-line stdout from raster_accum")
    p.add_argument("q", type=int)
    p.add_argument("objective", choices=("maxdev","range","L1","squared"))
    p.add_argument("cuts", help="new output file of cut child indices")
    p.add_argument("--labels", help="optional new output label raster")
    p.add_argument("--epsilon", type=str, help="optional relative approximation for range/L1/squared")
    args = p.parse_args()
    if not 1 <= args.q <= args.rows*args.cols:
        p.error("invalid partition count")
    if args.epsilon is not None and args.objective == "maxdev":
        p.error("maxdev is exact; epsilon is not used")
    meta = {k:int(v) for k,v in (part.split("=") for part in Path(args.metadata).read_text().split())}
    if meta["cells"] != args.rows*args.cols:
        p.error("metadata cell count does not match raster")
    with RasterFlowTree(args.rows,args.cols,args.directions,args.totals,
                        root=meta["root"],max_weight=meta["max_weight"]) as tree:
        if tree.total[tree.root] != meta["W"]:
            p.error("metadata weight does not match raster")
        if args.objective == "maxdev":
            cuts = _maxdev_cuts(tree,tree.max_weight,args.q)
        elif args.objective == "range":
            cuts = _range_tree(tree,tree.max_weight,args.q,epsilon=args.epsilon)
        else:
            cuts = _additive_tree(tree,tree.max_weight,args.q,
                                  squared=args.objective=="squared",epsilon=args.epsilon)
        a = _part_weights(tree,cuts)
        if len(cuts)!=args.q-1 or sum(a)!=meta["W"]:
            raise RuntimeError("invalid partition")
        with open(args.cuts,"x") as f:
            f.writelines(f"{v}\n" for v,_ in cuts)
        d = [abs(args.q*x-meta["W"]) for x in a]
        print(f"q={args.q} W={meta['W']} scaled_D={max(d)} range={max(a)-min(a)} "
              f"scaled_L1={sum(d)} scaled_squared={sum(x*x for x in d)}")
    if args.labels is not None:
        exe=Path(__file__).resolve().with_name("raster_accum")
        subprocess.run([exe,"label",str(args.rows),str(args.cols),args.directions,
                        args.cuts,args.labels,str(meta["root"])],check=True)


if __name__=="__main__":
    main()
