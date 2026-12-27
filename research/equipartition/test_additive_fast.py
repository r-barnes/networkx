from random import Random
from itertools import combinations
from fractions import Fraction
from additive_fast import minimum_additive, _envelope_squared, _pareto_l1
from test_reference import masses,objectives

def main():
    rng=Random(22)
    cases=0
    for n in range(1,10):
        for _ in range(20):
            parent={v:rng.randrange(v) for v in range(1,n)}
            for mode in range(3):
                w={v:rng.randrange(1000) for v in range(n)}
                if mode==1:
                    w=dict.fromkeys(w,1)
                if mode:
                    for v,u in reversed(list(parent.items())):
                        w[u]+=w[v]
                for q in range(1,n+1):
                    values=[objectives(masses(0,parent,w,c),q,sum(w.values())) for c in combinations(parent.items(),q-1)]
                    for squared in (False,True):
                        ix=3 if squared else 2
                        optimum=min(p[ix] for p in values)
                        for eps in (None,0.3):
                            got=minimum_additive(0,parent,w,q,squared=squared,epsilon=eps)
                            result=objectives(masses(0,parent,w,got),q,sum(w.values()))[ix]
                            assert len(got)==q-1
                            assert result<=optimum*(1 if eps is None else Fraction(13,10)),(w,q,squared,eps,result,optimum)
                            cases+=1
    # Exact rational local sources: common-denominator scaling and rounding.
    for n in range(2,8):
        for _ in range(10):
            parent={v:rng.randrange(v) for v in range(1,n)}
            w={v:Fraction(rng.randrange(1000),rng.randrange(1,20)) for v in range(n)}
            for v,u in reversed(list(parent.items())):
                w[u]+=w[v]
            q=rng.randrange(1,n+1)
            values=[objectives(masses(0,parent,w,c),q,sum(w.values())) for c in combinations(parent.items(),q-1)]
            for squared in (False,True):
                ix=3 if squared else 2
                optimum=min(p[ix] for p in values)
                for eps in (None,0.1):
                    got=minimum_additive(0,parent,w,q,squared=squared,epsilon=eps)
                    result=objectives(masses(0,parent,w,got),q,sum(w.values()))[ix]
                    assert result<=optimum*(1 if eps is None else Fraction(11,10))
                    cases+=1
    # Independent tests of continuation envelopes.
    for _ in range(1000):
        q=rng.randrange(1,10); W=rng.randrange(1,100)
        table={(0,x):(rng.randrange(100),None) for x in rng.sample(range(30),10)}
        l1=_pareto_l1(table,q)
        l2=_envelope_squared(table,q,W,30,100)
        for t in range(31):
            assert min(a+max(0,q*(x+t)-W) for (_,x),(a,_) in table.items())==min(
                a+max(0,q*(x+t)-W) for (_,x),(a,_) in l1.items())
            assert min(a+(q*(x+t)-W)**2 for (_,x),(a,_) in table.items())==min(
                a+(q*(x+t)-W)**2 for (_,x),(a,_) in l2.items())
        cases+=62
    print(cases,'comparisons passed')
if __name__=='__main__':main()
