from fractions import Fraction as F
from itertools import combinations

def check(bs, mode):
    p=len(bs)
    m=2*p
    X=3*(m+1)
    H=100*(m+1)**2
    N=3*H-(mode=="D6")
    T=(3*H*H+(5 if mode=="D6" else 7)*H-(2 if mode=="D6" else 0))//2
    bonus=3 if mode=="D6" else 1
    a0=F(N+bonus,2)
    A=T+a0
    C=sum(bs)
    aa=[a0+F(b,8*C) for b in bs+[0]*p]
    S=sum(aa)
    Q=sum(a*a for a in aa)
    B0=F(2*(m+1)+ (3 if mode=="D6" else 1))
    above0=[F(1)]*X
    above0[1]=F(2 if mode=="D6" else 1)
    for j,a in enumerate(aa,1):
        above0[3*j+1]=2*a-(1 if mode=="D6" else 0)
    running=F(0)
    for x in reversed(range(X)):
        running+=1+above0[x]
        B0+=running
    c0=(A-S-B0)/(T+3*N)
    cs=[c0]+[(A-a)/T for a in aa]
    ss=[F(1)]+[2*a-N*c-(2 if mode=="D6" else 0) for a,c in zip(aa,cs[1:])]
    assert all(F(1,2)<=v<=F(3,2) for v in cs+ss)
    def par(x,y):
        if y==0: return (x-1,0) if x else None
        if y==1: return (x,0)
        if y==2:
            if x%3==0: return (x+1,1 if mode=="D6" else 2)
            if x%3==2: return (x-1,2)
            return (x,1)
        if mode=="D6" and x%3==0: return (x+1,y-1)
        return (x,y-1)
    def kind(x,y):
        j=x//3
        if y>=2 and not(mode=="D6" and y==2 and x%3==0): return ("block",j)
        if j and ((y==1 and x%3==1) or (mode=="D6" and y==2 and x%3==0)):
            return ("stem",j)
        return ("backbone",0)
    def local(x,y):
        k,j=kind(x,y)
        if k=="block": return cs[j]
        if y==1 and x%3==1: return ss[x//3]
        return F(1)
    # Reverse topological order: descending elevation.
    def elev(v):
        x,y=v
        base=0 if y==0 else (1 if x%3==1 else 20) if y==1 else 2+20*(y-2)+(5,0,4)[x%3]
        return base*100*X+x
    vertices=[(x,y) for y in range(H+2) for x in range(X)]
    vertices.sort(key=elev,reverse=True)
    accum={}
    groupmass={}
    within={}
    for v in vertices:
        cv=local(*v)
        w=accum.get(v,F(0))+cv
        assert F(1,2)<=cv<=F(3,2)
        k=kind(*v)
        groupmass[k]=groupmass.get(k,F(0))+w
        parv=par(*v)
        if parv is not None:
            accum[parv]=accum.get(parv,F(0))+w
            assert elev(parv)<elev(v)
        if k[0]=="block":
            sub=within.get(v,F(0))+w
            if parv is not None and kind(*parv)==k:
                assert sub<=F(2,3)*A
                within[parv]=within.get(parv,F(0))+sub
    B=B0+3*N*c0
    assert groupmass[("block",0)]==A-S-B
    assert groupmass[("backbone",0)]==B
    for j,a in enumerate(aa,1):
        assert groupmass[("block",j)]==A-a
        assert groupmass[("stem",j)]==2*a
    assert sum(groupmass.values())==(m+1)*A
    assert A/3>S and A>2*S+B+max(aa)
    vals=[sum(aa[j] for j in idx) for k in range(m+1) for idx in combinations(range(m),k)]
    best=min(abs(2*v-S) for v in vals)
    expected=any(2*sum(bs[j] for j in idx)==C for k in range(p+1) for idx in combinations(range(p),k))
    assert (best==0)==expected
    print(mode,bs,len(vertices),"source range",float(min(cs+ss)),float(max(cs+ss)),"PARTITION",expected,flush=True)

for bs in ([1],[1,1],[1,2,4]):
    for mode in ("D4","D6","D8"):
        check(list(bs),mode)
