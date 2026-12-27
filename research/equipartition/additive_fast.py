"""Incumbent-bounded exact and approximation algorithms for additive penalties."""
from fractions import Fraction
from math import isqrt
from scalable import WindowTree, _part_weights, _scale, _maxdev_cuts, _reweighted


def _pareto_l1(table,q):
    # For a fixed count, (closed overflow, closed overflow+q*open mass)
    # is a sufficient two-coordinate dominance order.
    result={}
    groups={}
    for (k,x),entry in table.items():
        groups.setdefault(k,[]).append((x,entry))
    for k,group in groups.items():
        front=[]
        best=float('inf')
        for x,entry in sorted(group,key=lambda item:item[0]):
            if entry[0]<best:
                best=entry[0]
                front.append((x,entry))
        best=float('inf')
        for x,entry in reversed(front):
            value=entry[0]+q*x
            if value<best:
                best=value
                result[k,x]=entry
    return result


def _envelope_squared(table,q,W,remaining,U):
    # a+(q*x-W+q*t)^2 differs from a line in t by a common quadratic.
    # Retain precisely a lower envelope of those lines for integer t>=0.
    result={}
    groups={}
    for (k,x),entry in table.items():
        groups.setdefault(k,[]).append((x,entry))
    for k,group in groups.items():
        hull=[]
        for x,entry in sorted(group,key=lambda item:item[0],reverse=True):
            d=q*x-W
            slope,intercept=2*q*d,entry[0]+d*d
            start=0
            while hull:
                old_slope,old_intercept,old_start,_,_=hull[-1]
                den=old_slope-slope
                start=max(0,-((old_intercept-intercept)//den))
                if start>old_start:
                    break
                hull.pop()
            if not hull:
                start=0
            hull.append((slope,intercept,start,x,entry))
        tmax=min(remaining,max(0,U-min(x for x,_ in group)))
        for _,_,start,x,entry in hull:
            if start>tmax:
                break
            result[k,x]=entry
    return result


def _minimum(tree, q, incumbent, squared, stats=None):
    W=tree.total[tree.root]

    def cost(x):
        d=abs(q*x-W)
        return d*d if squared else max(0,q*x-W)

    E=sum(map(cost,_part_weights(tree,incumbent)))
    if E==0:
        return incumbent

    # The optimum cannot exceed the incumbent; conservation bounds the
    # largest individual deviation more tightly than the full cost budget.
    dmax=isqrt(E*(q-1)//q) if squared else E
    L=max(0,(W-dmax+q-1)//q)
    U=(W+dmax)//q

    order=[tree.root]
    children={}
    for v in order:
        if not squared and L==0 and q*tree.total[v]<=W:
            children[v]=None  # all closed parts here have zero overflow
        else:
            children[v]=[c for c in tree.children[v] if tree.total[c]>=L]
            order.extend(children[v])
    if stats is not None:
        stats.update(skeleton=len(order),peak_states=0,transitions=0)

    def promising(k,x,value,B):
        if k>=q or x>U or value>=E:
            return False
        # Total signed deviation of the already closed components.
        S=q*(B-x)-k*W
        r=q-k
        d0=q*x-W
        if not squared:
            # Unfinished components must cancel S; open mass cannot decrease.
            return value+max(0,-S,d0)<E
        if S*S >= (E-value)*r:
            return False
        # If open mass already exceeds the unconstrained optimum of the
        # remaining components, the constrained quadratic bound is stronger.
        if r>1 and r*d0 > -S:
            return d0*d0*(r-1)+(S+d0)**2 < (E-value)*(r-1)
        return True

    tables={}
    for v in reversed(order):
        if children[v] is None:
            B=tree.total[v]
            branches=sorted(tree.children[v],key=lambda c:tree.total[c],reverse=True)
            # Determine min(q-1, number of edges), without visiting more
            # than q vertices of this disjoint terminal subtree.
            cap=0
            pending=list(branches)
            while pending and cap<q-1:
                c=pending.pop()
                cap+=1
                pending.extend(tree.children[c])
            open_mass=B
            table={}
            for k in range(cap+1):
                if k and k<=len(branches):
                    open_mass-=tree.total[branches[k-1]]
                if promising(k,open_mass,0,B):
                    table[k,open_mass]=(0,('small',v,k))
            tables[v]=table
            if stats is not None:
                stats['peak_states']=max(stats['peak_states'],len(table))
            continue
        B=tree.total[v]-sum(tree.total[c] for c in children[v])
        table={(0,B):(0,None)} if promising(0,B,0,B) else {}
        for c in children[v]:
            child=tables.pop(c)
            B+=tree.total[c]
            # Cutting a child removes dependence on its open mass. Precompute
            # the cheapest closure once for every count.
            closed={}
            for (j,y),(b,pb) in child.items():
                value=b+cost(y)
                if j not in closed or value<closed[j][0]:
                    closed[j]=value,pb
            merged={}
            for (i,x),(a,pa) in table.items():
                for (j,y),(b,pb) in child.items():
                    k,mass,value=i+j,x+y,a+b
                    key=k,mass
                    if promising(k,mass,value,B) and (key not in merged or value<merged[key][0]):
                        merged[key]=value,(pa,pb,None)
                for j,(b,pb) in closed.items():
                    k,value=i+j+1,a+b
                    key=k,x
                    if promising(k,x,value,B) and (key not in merged or value<merged[key][0]):
                        merged[key]=value,(pa,pb,(c,v))
            if stats is not None:
                stats['transitions']+=len(table)*(len(child)+len(closed))
            table=(_envelope_squared(merged,q,W,W-B,U) if squared
                   else _pareto_l1(merged,q))
            if stats is not None:
                stats['peak_states']=max(stats['peak_states'],len(table))
        tables[v]=table
    best=min(((a+cost(x),p) for (k,x),(a,p) in tables[tree.root].items() if k==q-1),
             key=lambda pair:pair[0],default=None)
    if best is None or best[0]>=E:
        return incumbent
    stack=[best[1]]
    cuts=[]
    while stack:
        pointer=stack.pop()
        if pointer is not None:
            a,b,edge=pointer
            if a=='small':
                v,k=b,edge
                branches=sorted(tree.children[v],key=lambda c:tree.total[c],reverse=True)
                cuts.extend((c,v) for c in branches[:k])
                k-=min(k,len(branches))
                pending=[(d,c) for c in branches for d in tree.children[c]]
                while k:
                    c,u=pending.pop()
                    cuts.append((c,u))
                    k-=1
                    pending.extend((d,c) for d in tree.children[c])
            else:
                stack.extend((a,b))
                if edge is not None:
                    cuts.append(edge)
    return cuts


def minimum_additive(root,parent,weights,q,*,squared=False,epsilon=None,stats=None):
    """Exact integer solver, or (1+epsilon) approximation for rational weights.

    Epsilon in (0,1] is optional; without it, exact rational scaling is
    possible but potentially very expensive. The rounding algorithm does not
    round individual node weights: it rounds exact upstream subtree totals.
    """
    scaled,_=_scale(weights)
    tree=WindowTree(root,parent,scaled)
    return _additive_tree(tree,max(scaled.values()),q,squared=squared,epsilon=epsilon,stats=stats)


def _additive_tree(tree,max_node,q,*,squared=False,epsilon=None,stats=None):
    incumbent=_maxdev_cuts(tree,max_node,q)
    W=tree.total[tree.root]
    D=max(abs(q*x-W) for x in _part_weights(tree,incumbent))
    if D==0:
        return incumbent
    if epsilon is not None:
        eps=Fraction(str(epsilon))
        if not 0<eps<=1:
            raise ValueError("epsilon must be in (0, 1]")
        # D/q is the exact max-deviation optimum on the original scale.
        delta=eps*D/((12 if squared else 4)*q*q)
        if delta>1:  # Otherwise exact integer weights are already at finer precision.
            numerator,denominator=delta.numerator,delta.denominator
            tree=_reweighted(tree,denominator,numerator)
            if stats is not None:
                stats['rounding_step']=str(delta)
    return _minimum(tree,q,incumbent,squared,stats)
