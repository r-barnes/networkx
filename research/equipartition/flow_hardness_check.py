from fractions import Fraction

NEIGHBORS = {
    "D4": [(1,0),(-1,0),(0,1),(0,-1)],
    "D6": [(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)],
    "D8": [(dx,dy) for dx in (-1,0,1) for dy in (-1,0,1) if dx or dy],
}

def check(p, mode):
    m = 2*p
    width = 3*(m+1)
    H = 10*(m+1)
    A = 3*H
    scale = 100*width
    def z(x,y):
        if y == 0: base = 0
        elif y == 1: base = 1 if x%3 == 1 else 20
        else: base = 2+20*(y-2)+(5,0,4)[x%3]
        return scale*base+x
    def desired(x,y):
        if y == 0: return (x-1,0) if x else None
        if y == 1: return (x,0)
        if y == 2:
            if x%3 == 0: return (x+1,1 if mode=="D6" else 2)
            if x%3 == 2: return (x-1,2)
            return (x,1)
        if mode=="D6" and x%3 == 0: return (x+1,y-1)
        return (x,y-1)
    parent = {}
    for y in range(H+2):
        for x in range(width):
            candidates=[]
            for dx,dy in NEIGHBORS[mode]:
                xx,yy=x+dx,y+dy
                if 0<=xx<width and 0<=yy<H+2 and z(x,y)>z(xx,yy):
                    dz=z(x,y)-z(xx,yy)
                    candidates.append((Fraction(dz*dz,dx*dx+dy*dy if mode=="D8" else 1),(xx,yy)))
            candidates.sort(reverse=True)
            assert not candidates or len(candidates)==1 or candidates[0][0]>candidates[1][0], (mode,x,y,candidates)
            got = candidates[0][1] if candidates else None
            assert got==desired(x,y), (mode,x,y,got,desired(x,y))
            parent[x,y]=got
    # Exact node weights; source PARTITION instances may be arbitrary integers.
    b = [2**i+3 for i in range(p)] + [0]*p
    B0=sum(b)
    aa=[Fraction(1,2)+Fraction(t,4*B0) for t in b]
    S=sum(aa)
    block={}
    stem={}
    backbone=set()
    for x,y in parent:
        j=x//3
        if y>=2 and not(mode=="D6" and y==2 and x%3==0):
            block.setdefault(j,set()).add((x,y))
        elif j and ((y==1 and x%3==1) or (mode=="D6" and y==2 and x%3==0)):
            stem.setdefault(j,set()).add((x,y))
        else:
            backbone.add((x,y))
    B=len(backbone)
    weights={v:Fraction(1) for v in backbone}
    for j,vs in stem.items():
        for v in vs: weights[v]=2*aa[j-1]/len(vs)
    for j,vs in block.items():
        mass=A-S-B if j==0 else A-aa[j-1]
        for v in vs: weights[v]=mass/len(vs)
        assert all(weights[v]>=Fraction(1,2) and weights[v]<=Fraction(3,2) for v in vs)
        # Every internal edge cut can isolate at most 2A/3 within block.
        sub={v:weights[v] for v in vs}
        for v in sorted(vs,key=lambda v:z(*v),reverse=True):
            par=parent[v]
            if par in vs:
                assert sub[v] <= Fraction(2*A,3), (mode,j,v,sub[v])
                sub[par]+=sub[v]
        assert sum(weights[v] for v in vs)==mass
    assert all(Fraction(1,2)<=w<=Fraction(3,2) for w in weights.values())
    assert sum(weights.values())==(m+1)*A
    assert Fraction(A,3)>S and A>2*S+B+1
    print(mode,p,len(parent), "strict steepest directions, block masses, bounds OK")
for p in [1,2,5,15]:
    for mode in NEIGHBORS: check(p,mode)
