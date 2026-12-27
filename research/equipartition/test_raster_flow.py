from array import array
from pathlib import Path
from random import Random
import subprocess
import tempfile

from compact_flow import CompactFlowTree
from raster_flow import OFFSETS,RasterFlowTree
from scalable import _maxdev_cuts,_range_tree,_part_weights
from additive_fast import _additive_tree


def main():
    rng=Random(53)
    exe=Path(__file__).resolve().with_name("raster_accum")
    cases=0
    with tempfile.TemporaryDirectory() as directory:
        for rows,cols in [(1,1),(1,8),(8,1),(3,3),(4,4),(10,12)]:
            for _ in range(5):
                n=rows*cols
                # Grow an arbitrary single-outlet D8 tree from a random root.
                root=rng.randrange(n)
                parent=array("i",[-2])*n
                parent[root]=-1
                dirs=bytearray([8])*n
                order=[root]
                for v in order:
                    r,c=divmod(v,cols)
                    ds=list(range(8));rng.shuffle(ds)
                    for d in ds:
                        dr,dc=OFFSETS[d]
                        rr,cc=r+dr,c+dc
                        if 0<=rr<rows and 0<=cc<cols:
                            u=rr*cols+cc
                            if parent[u]==-2:
                                parent[u]=v
                                dirs[u]=(d+4)%8
                                order.append(u)
                base=Path(directory)
                d,t,s=[base/p for p in ("dir","total","scratch")]
                d.write_bytes(dirs)
                result=subprocess.check_output([exe,"accumulate",str(rows),str(cols),d,t,s],text=True)
                meta={k:int(v) for k,v in (part.split("=") for part in result.split())}
                other=CompactFlowTree(parent)
                with RasterFlowTree(rows,cols,d,t,root=meta["root"],max_weight=meta["max_weight"]) as tree:
                    assert list(tree.total)== list(other.total)
                    assert list(tree.parent)==list(parent)
                    assert tree.max_weight==other.max_weight
                    for v in range(n):
                        assert set(tree.children[v])==set(other.children[v])
                    for q in set((1,min(3,n),min(6,n))):
                        for fn,objective in [
                            (_maxdev_cuts,lambda a:max(abs(q*x-sum(a)) for x in a)),
                            (_range_tree,lambda a:max(a)-min(a)),
                            (_additive_tree,lambda a:sum(abs(q*x-sum(a)) for x in a)),
                            (lambda *args:_additive_tree(*args,squared=True),lambda a:sum((q*x-sum(a))**2 for x in a))]:
                            cuts=fn(tree,tree.max_weight,q)
                            want=fn(other,other.max_weight,q)
                            assert len(cuts)==q-1
                            assert objective(_part_weights(tree,cuts))==objective(_part_weights(other,want))
                            cases+=1
                    roots=base/"cuts"
                    labels=base/"labels"
                    roots.write_text("".join(f"{v}\n" for v,_ in cuts))
                    subprocess.run([exe,"label",str(rows),str(cols),d,roots,labels,str(root)],check=True)
                    ids=labels.read_bytes()
                    cut_ids={v:i+1 for i,(v,_) in enumerate(cuts)}
                    assert len(ids)==n
                    for v in order:
                        expected=cut_ids.get(v,0 if v==root else ids[parent[v]])
                        assert ids[v]==expected
                    roots.unlink();labels.unlink()
                for side in (1,2,3,8):
                    tt=base/"tiled"
                    subprocess.run([exe,"tiled",str(rows),str(cols),d,tt,str(side)],check=True,capture_output=True)
                    assert tt.read_bytes()==t.read_bytes()
                    tt.unlink()
                local=array("I",(rng.randrange(10) for _ in range(n)))
                lp,tt=base/"local",base/"weighted"
                lp.write_bytes(local.tobytes())
                out=subprocess.check_output([exe,"tiled",str(rows),str(cols),d,tt,"2",lp],text=True)
                weighted_meta={k:int(v) for k,v in (part.split("=") for part in out.split())}
                weighted=CompactFlowTree(parent,local)
                with RasterFlowTree(rows,cols,d,tt,root=root,max_weight=weighted_meta["max_weight"]) as tree:
                    assert list(tree.total)==list(weighted.total)
                    assert tree.max_weight==weighted.max_weight
                lp.unlink();tt.unlink()
                d.unlink();t.unlink()
        # A disconnected 2-cycle plus an outlet must fail.
        d.write_bytes(bytes([8,2,6]))
        result=subprocess.run([exe,"accumulate","1","3",d,t,s],capture_output=True)
        assert result.returncode!=0
        d.write_bytes(bytes([8]+[6]*299))
        roots=base/"cuts"; labels=base/"labels"
        roots.write_text("".join(f"{v}\n" for v in range(1,300)))
        subprocess.run([exe,"label","1","300",d,roots,labels,"0"],check=True)
        ids=array("H");ids.frombytes(labels.read_bytes())
        assert list(ids)==list(range(300))
    print(cases,"raster objective comparisons passed; totals and links also checked")

if __name__=="__main__":
    main()
