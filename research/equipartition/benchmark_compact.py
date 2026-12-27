from array import array
from math import sqrt
from random import Random
from time import perf_counter
from resource import getrusage,RUSAGE_SELF
from compact_flow import CompactFlowTree
from scalable import _maxdev_tree, _maxdev_cuts, _range_tree, _part_weights
from additive_fast import _additive_tree

def d8_parent(side):
    # Rolling two rows of elevations; exact same synthetic DEM as d8_dem.
    rng=Random(123)
    parent=array('i',[-1])
    previous=[]
    for r in range(side):
        row=[r+c+0.45*rng.random() for c in range(side)]
        for c in range(side):
            if r==c==0: continue
            v=r*side+c
            choices=[]
            if r: choices.append((row[c]-previous[c],v-side))
            if c: choices.append((row[c]-row[c-1],v-1))
            if r and c: choices.append(((row[c]-previous[c-1])/sqrt(2),v-side-1))
            parent.append(max(choices)[1])
        previous=row
    return parent

if __name__=='__main__':
    import sys
    side=int(sys.argv[1]); q=int(sys.argv[2])
    t=perf_counter(); parent=d8_parent(side); t1=perf_counter()
    tree=CompactFlowTree(parent); t2=perf_counter()
    cuts=_maxdev_cuts(tree,tree.max_weight,q); t3=perf_counter()
    masses=_part_weights(tree,cuts)
    assert len(cuts)==q-1 and sum(masses)==tree.total[tree.root]
    print(f'n={side*side} q={q} routing={t1-t:.3f}s accumulation={t2-t1:.3f}s solve={t3-t2:.3f}s peak_RSS={getrusage(RUSAGE_SELF).ru_maxrss/1024:.1f}MiB D_scaled={max(abs(q*x-tree.total[tree.root]) for x in masses)}',flush=True)

    if '--all' in sys.argv:
        for name,f in [('range',_range_tree),('L1',_additive_tree),
                       ('squared',lambda *a,**kw:_additive_tree(*a,squared=True,**kw))]:
            stats={}; start=perf_counter()
            cuts=f(tree,tree.max_weight,q,stats=stats)
            a=_part_weights(tree,cuts)
            d=[abs(q*x-tree.total[tree.root]) for x in a]
            assert len(cuts)==q-1 and sum(a)==tree.total[tree.root]
            print(f'{name}: {perf_counter()-start:.3f}s D={max(d)} R={max(a)-min(a)} '
                  f'L1={sum(d)} squared={sum(x*x for x in d)} {stats} '
                  f'RSS={getrusage(RUSAGE_SELF).ru_maxrss/1024:.1f}MiB',flush=True)
