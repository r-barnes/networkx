from itertools import combinations
from random import Random
from fractions import Fraction

from scalable import WindowTree, max_absolute_deviation, minimum_range, _extreme_bounds, _part_weights
from test_reference import masses, objectives

def main():
    rng = Random(51)
    cases = 0
    for n in range(1, 10):
        for _ in range(20):
            parent = {i:rng.randrange(i) for i in range(1,n)}
            w = {i:rng.randrange(5) for i in range(n)}
            for i,u in reversed(list(parent.items())):
                w[u] += w[i]
            for q in range(1,n+1):
                weights = [masses(0,parent,w,c) for c in combinations(parent.items(),q-1)]
                for _ in range(5):
                    L=rng.randrange(sum(w.values())+1)
                    U=rng.randrange(L,sum(w.values())+1)
                    want=any(min(p)>=L and max(p)<=U for p in weights)
                    tree=WindowTree(0,parent,w)
                    got=tree.solve(q,L,U,True)
                    assert (got is not None)==want==(tree.solve(q,L,U))
                    if got is not None:
                        p=masses(0,parent,w,got)
                        assert len(got)==q-1 and min(p)>=L and max(p)<=U
                    cases+=1
                got=max_absolute_deviation(0,parent,w,q)
                assert objectives(masses(0,parent,w,got),q,sum(w.values()))[0]==min(
                    objectives(p,q,sum(w.values()))[0] for p in weights)
                got=minimum_range(0,parent,w,q)
                assert objectives(masses(0,parent,w,got),q,sum(w.values()))[1]==min(
                    objectives(p,q,sum(w.values()))[1] for p in weights)
                approx=minimum_range(0,parent,w,q,epsilon=0.2)
                assert objectives(masses(0,parent,w,approx),q,sum(w.values()))[1]<=Fraction(6,5)*min(
                    objectives(p,q,sum(w.values()))[1] for p in weights)
                tree=WindowTree(0,parent,w)
                M,m,a,b=_extreme_bounds(tree,q,max(w.values()))
                assert M==min(map(max,weights)) and m==max(map(min,weights))
                assert max(_part_weights(tree,a))==M and min(_part_weights(tree,b))==m
                cases+=3
    # Independent rational weights, including the published range counterexample.
    for n in range(2,8):
        for _ in range(10):
            parent={i:rng.randrange(i) for i in range(1,n)}
            w={i:Fraction(rng.randrange(20),rng.randrange(1,6)) for i in range(n)}
            q=rng.randrange(1,n+1)
            optimum=min(objectives(masses(0,parent,w,c),q,sum(w.values()))[1]
                        for c in combinations(parent.items(),q-1))
            for eps in (None,0.1):
                cuts=minimum_range(0,parent,w,q,epsilon=eps)
                got=objectives(masses(0,parent,w,cuts),q,sum(w.values()))[1]
                assert (got==optimum if eps is None else got<=Fraction(11,10)*optimum)
                cases+=1
    p={1:0,2:0,3:2,4:0};w={0:39,1:4,2:23,3:11,4:1}
    assert objectives(masses(0,p,w,minimum_range(0,p,w,4)),4,sum(w.values()))[1]==36
    print(cases+1,'comparisons passed')
if __name__ == '__main__': main()
