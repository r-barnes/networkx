from random import Random
from time import perf_counter
from reference import max_absolute_deviation as slow
from scalable import max_absolute_deviation as fast
from test_reference import masses, objectives


def drainage_grid(side, seed=123):
    """Single outlet, monotone routing on D4 grid edges (not a DEM solver)."""
    rng=Random(seed)
    parent={}
    w={0:1}
    # Row-major order: both upstream choices have smaller linear indices.
    for v in range(1,side*side):
        r,c=divmod(v,side)
        parent[v]=v-1 if r==0 or (c>0 and rng.random()<0.5) else v-side
        w[v]=1
    for v,u in reversed(list(parent.items())):
        w[u]+=w[v]
    return parent,w

def main():
    for side,q,baseline in [(20,10,True),(40,10,True),(100,20,False),
                             (316,50,False),(1000,100,False)]:
        parent,w=drainage_grid(side)
        for name,fn in [('fast',fast)]+([('reference',slow)] if baseline else []):
            t=perf_counter()
            cuts=fn(0,parent,w,q)
            elapsed=perf_counter()-t
            d=objectives(masses(0,parent,w,cuts),q,sum(w.values()))[0]
            print(f'{side*side:>8} {q:>4} {name:>10} {elapsed:8.3f}s scaled_D={d}',flush=True)

if __name__=='__main__': main()


def d8_dem(side,seed=123):
    """Strict steepest D8 routing on an artificial, depression-free DEM."""
    from math import sqrt
    rng=Random(seed)
    elev=[r+c+0.45*rng.random() for r in range(side) for c in range(side)]
    parent={}
    w=dict.fromkeys(range(side*side),1)
    for v in range(1,side*side):
        r,c=divmod(v,side)
        options=[]
        if r: options.append((elev[v]-elev[v-side],v-side))
        if c: options.append((elev[v]-elev[v-1],v-1))
        if r and c: options.append(((elev[v]-elev[v-side-1])/sqrt(2),v-side-1))
        parent[v]=max(options)[1]
    for v,u in reversed(list(parent.items())):
        w[u]+=w[v]
    return parent,w
