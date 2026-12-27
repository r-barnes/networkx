"""End-to-end generated raster benchmark. Temporary mapped files are deleted."""
import argparse
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from resource import getrusage,RUSAGE_SELF,RUSAGE_CHILDREN

from raster_flow import RasterFlowTree
from scalable import _maxdev_cuts,_range_tree,_part_weights
from additive_fast import _additive_tree


def run(side,q,all_objectives,labels=False,tile=None):
    executable=Path(__file__).resolve().with_name("raster_accum")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        d,t,s=(str(Path(directory)/p) for p in ("directions","totals","scratch"))
        start=perf_counter()
        subprocess.run([executable,"generate",str(side),str(side),d],check=True)
        t1=perf_counter()
        cmd=[executable,"accumulate",str(side),str(side),d,t,s] if tile is None else [executable,"tiled",str(side),str(side),d,t,str(tile)]
        result=subprocess.check_output(cmd,text=True)
        t2=perf_counter()
        meta={k:int(v) for k,v in (part.split("=") for part in result.split())}
        print(f"{side**2} cells, routing={t1-start:.3f}s accumulation={t2-t1:.3f}s {result.strip()}",flush=True)
        with RasterFlowTree(side,side,d,t,root=meta["root"],max_weight=meta["max_weight"]) as tree:
            methods=[("maxdev",_maxdev_cuts)]
            if all_objectives:
                methods.extend([("range",_range_tree),("L1",_additive_tree),
                                ("squared",lambda *a:_additive_tree(*a,squared=True))])
            for name,method in methods:
                start=perf_counter()
                cuts=method(tree,tree.max_weight,q)
                masses=_part_weights(tree,cuts)
                assert len(cuts)==q-1 and sum(masses)==tree.total[tree.root]
                dabs=[abs(q*x-tree.total[tree.root]) for x in masses]
                print(f"{name}: {perf_counter()-start:.3f}s D={max(dabs)} R={max(masses)-min(masses)} "
                      f"L1={sum(dabs)} squared={sum(x*x for x in dabs)}",flush=True)
            if labels:
                cp,lp=(Path(directory)/p for p in ("cuts","labels"))
                cp.write_text("".join(f"{v}\n" for v,_ in cuts))
                start=perf_counter()
                subprocess.run([executable,"label",str(side),str(side),d,cp,lp,str(tree.root)],check=True)
                print(f"labels: {perf_counter()-start:.3f}s bytes={lp.stat().st_size}",flush=True)
        print("peak RSS MiB:",getrusage(RUSAGE_SELF).ru_maxrss/1024,
              "native child peak RSS MiB:",getrusage(RUSAGE_CHILDREN).ru_maxrss/1024,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("side",type=int)
    parser.add_argument("q",type=int)
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--labels",action="store_true")
    parser.add_argument("--tile",type=int)
    args=parser.parse_args()
    run(args.side,args.q,args.all,args.labels,args.tile)
