"""Research implementation of exact window DP with contraction and traceback."""
from fractions import Fraction
from math import lcm

from reference import _children, _compress, _hits


class WindowTree:
    def __init__(self, root, parent, weights):
        self.root = root
        self.parent = parent
        self.children = _children(root, parent)
        self.total = weights.copy()
        self.max_weight = max(weights.values())
        for v, u in reversed(list(parent.items())):
            self.total[u] += self.total[v]

    def solve(self, q, lower, upper, witness=False):
        """Return feasibility, or a cut list (None if infeasible)."""
        lower = max(0, lower)
        if lower > upper:
            return None if witness else False
        W = self.total[self.root]
        if not q*lower <= W <= q*upper:
            return None if witness else False
        if lower==0 and hasattr(self,"max_weight"):
            if upper<self.max_weight:
                return None if witness else False
            cuts=_minmax_probe(self,upper)
            if len(cuts)>=q:
                return None if witness else False
            return _extend_cuts(self,cuts,q) if witness else True
        if upper>=W:
            cuts,count=_maxmin_probe(self,lower)
            if count<q:
                return None if witness else False
            return cuts[:q-1] if witness else True
        # Only visit subtrees capable of containing a closed component.
        order = [self.root]
        active = {}
        for v in order:
            active[v] = [c for c in self.children[v] if self.total[c] >= lower]
            order.extend(active[v])
        tables = {}
        for v in reversed(order):
            w = self.total[v] - sum(self.total[c] for c in active[v])
            B = w
            table = {0: [(w, w)]} if w <= upper else {}
            if witness:
                stages = [table]
            for c in active[v]:
                B += self.total[c]
                child = tables[c][-1] if witness else tables.pop(c)
                candidates = {}
                for i, a in table.items():
                    for j, b in child.items():
                        if i+j < q:
                            candidates.setdefault(i+j, []).extend(
                                (x+z, y+t) for x,y in a for z,t in b
                            )
                        if i+j+1 < q and _hits(b, lower, upper):
                            candidates.setdefault(i+j+1, []).extend(a)
                table = {}
                for k, spans in candidates.items():
                    # The unfinished part plus all unprocessed mass must
                    # fund exactly q-k final components. Never clip a span.
                    min_open = max(0, (q-k)*lower - (W-B))
                    max_open = min(upper, (q-k)*upper - (W-B))
                    s = [span for span in _compress(spans, upper-lower, max_open)
                         if span[1] >= min_open]
                    if s:
                        table[k] = s
                if witness:
                    stages.append(table)
            tables[v] = stages if witness else table
        final = tables[self.root][-1] if witness else tables[self.root]
        if not _hits(final.get(q-1, []), lower, upper):
            return None if witness else False
        if not witness:
            return True

        # Iterative traceback. Each goal is a stage, count and query window.
        # A keep first retrieves a parent mass, then shifts the child's query.
        # A cut retrieves both independent goals and returns the parent mass.
        cuts = []
        stack = [('goal', self.root, len(active[self.root]), q-1, lower, upper)]
        values = []
        while stack:
            task = stack.pop()
            match task:
                case ('goal', v, stage, k, lo, hi):
                    if stage == 0:
                        x = tables[v][0][0][0][0]
                        assert lo <= x <= hi
                        values.append(x)
                        continue
                    c = active[v][stage-1]
                    p, child = tables[v][stage-1], tables[c][-1]
                    choice = _transition(p, child, k, lo, hi, lower, upper)
                    assert choice is not None
                    i, j, span = choice
                    if span is None:
                        cuts.append((c, v))
                        stack.append(('discard',))
                        stack.append(('goal', c, len(active[c]), j, lower, upper))
                        stack.append(('goal', v, stage-1, i, lo, hi))
                    else:
                        a,b = span
                        stack.append(('keep', c, j, lo, hi))
                        stack.append(('goal', v, stage-1, i, lo-b, hi-a))
                case ('keep', c, j, lo, hi):
                    x = values.pop()
                    stack.append(('add', x))
                    stack.append(('goal', c, len(active[c]), j, lo-x, hi-x))
                case ('add', x):
                    values.append(x+values.pop())
                case ('discard',):
                    values.pop()
        assert len(values) == 1 and lower <= values[0] <= upper
        assert len(cuts) == q-1
        return cuts


def _transition(parent, child, k, lo, hi, lower, upper):
    for i, a in parent.items():
        j = k-i-1
        if j in child and _hits(a, lo, hi) and _hits(child[j], lower, upper):
            return i,j,None
        j = k-i
        if j in child:
            for x,y in a:
                for z,t in child[j]:
                    if x+z <= hi and y+t >= lo:
                        return i,j,(z,t)
    return None


class _TotalsView:
    def __init__(self,totals,numerator,denominator):
        self.totals=totals
        self.numerator=numerator
        self.denominator=denominator

    def __getitem__(self,v):
        return self.totals[v]*self.numerator//self.denominator


def _reweighted(tree,numerator,denominator=1):
    # A lightweight view: scaled totals, or floors of scaled totals.
    # Flooring totals yields nonnegative node weights by superadditivity.
    view=object.__new__(WindowTree)
    view.root,view.parent,view.children=tree.root,tree.parent,tree.children
    view.total=_TotalsView(tree.total,numerator,denominator)
    if denominator==1 and hasattr(tree,"max_weight"):
        view.max_weight=tree.max_weight*numerator
    return view


def _maxdev_cuts(tree,max_weight,q,bounds=None):
    if bounds is not None:
        M,m,a,b=bounds
        bounds=(q*M,q*m,a,b)
    return _maxdev_tree(_reweighted(tree,q),q*max_weight,q,bounds)


def _scale(weights, q=1):
    if all(isinstance(w,int) for w in weights.values()):
        return {v:q*w for v,w in weights.items()}, q
    rational = {v:Fraction(w) for v,w in weights.items()}
    scale = lcm(*(w.denominator for w in rational.values()))*q
    return {v:int(w*scale) for v,w in rational.items()},scale


def max_absolute_deviation(root, parent, weights, q):
    scaled, _ = _scale(weights,q)
    tree = WindowTree(root,parent,scaled)
    return _maxdev_tree(tree,max(scaled.values()),q)


def _maxdev_tree(tree,maxw,q,bounds=None):
    W=tree.total[tree.root]
    mean=W//q
    lo=max(0,maxw-mean)
    # If M>=2A the negative deviation can never dominate the positive
    # deviation. A heavy vertex alone certifies this condition.
    if lo>=mean:
        return bounds[2] if bounds is not None else _minimum_maximum(tree,q,maxw)[1]

    def probe(d,witness=False):
        return tree.solve(q,mean-d,mean+d,witness)

    # Since all vertex weights have been multiplied by q, an attainable
    # deviation has one of two residues modulo q. Search only these.
    residues=(mean%q,(-mean)%q)
    def next_value(d):
        return min(d+(r-d)%q for r in residues)
    def previous_value(d):
        return max(d-(d-r)%q for r in residues)

    if bounds is not None or q>=64 or 2*maxw>=mean:
        # Reuse greedy bounds near the heavy-outlet regime.
        M,m,a,b=bounds if bounds is not None else _extreme_bounds(tree,q,maxw)
        if M>=2*mean:
            return a
        lo=max(M-mean,mean-m)
        hi,witness=min(((max(abs(x-mean) for x in _part_weights(tree,c)),c)
                        for c in (a,b)),key=lambda pair:pair[0])
        if hi==lo:
            return witness
        if probe(lo):
            return probe(lo,True)
        # Locate a nearby feasible value without spending broad-window
        # probes when the rigorous greedy lower bound is already tight.
        origin=lo
        lo=next_value(lo+1)
        step=q
        while lo<hi:
            trial=min(hi,next_value(origin+step))
            if trial>=hi:
                break
            if probe(trial):
                hi=trial
                break
            lo=next_value(trial+1)
            step*=2
    else:
        lo=next_value(lo)
        hi=next_value(min(W,max(lo,maxw)))
        while not probe(hi):
            lo=next_value(hi+1)
            hi=next_value(min(W,2*hi+1))
    while lo<hi:
        mid=previous_value((lo+hi)//2)
        if probe(mid):
            hi=mid
        else:
            lo=next_value(mid+1)
    return probe(lo,True)


def _part_weights(tree, cuts):
    """Component weights using only paths between cut edges, not all vertices."""
    roots = {v for v,_ in cuts}
    roots.add(tree.root)
    masses = {v:tree.total[v] for v in roots}
    nearest = {v:v for v in roots}
    for v,_ in cuts:
        u = tree.parent[v]
        path = []
        while u not in nearest:
            path.append(u)
            u = tree.parent[u]
        ancestor = nearest[u]
        nearest.update(dict.fromkeys(path,ancestor))
        masses[ancestor] -= tree.total[v]
    return list(masses.values())


def _minmax_probe(tree, U):
    order = [tree.root]
    for v in order:
        order.extend(c for c in tree.children[v] if tree.total[c]>U)
    loads = {}
    cuts = []
    for v in reversed(order):
        w = tree.total[v] - sum(tree.total[c] for c in tree.children[v])
        for x,c in sorted(((loads.get(c,tree.total[c]), c) for c in tree.children[v]),
                          key=lambda pair:pair[0]):
            if w+x<=U:
                w+=x
            else:
                cuts.append((c,v))
        loads[v]=w
    return cuts


def _maxmin_probe(tree, L):
    order = [tree.root]
    for v in order:
        order.extend(c for c in tree.children[v] if tree.total[c]>=L)
    loads = {}
    cuts = []
    for v in reversed(order):
        w = tree.total[v]-sum(tree.total[c] for c in tree.children[v] if c in loads)
        for c in tree.children[v]:
            if c in loads:
                x=loads[c]
                if x>=L:
                    cuts.append((c,v))
                else:
                    w+=x
        loads[v]=w
    return cuts, len(cuts)+(loads[tree.root]>=L)


def _extend_cuts(tree,cuts,q):
    if len(cuts)<q-1:
        from itertools import islice
        already=set(cuts)
        edges=(tree.parent.items() if hasattr(tree.parent,"items") else
               ((v,u) for v,u in enumerate(tree.parent) if u!=-1))
        cuts.extend(islice((e for e in edges if e not in already),q-1-len(cuts)))
    return cuts


def _minimum_maximum(tree,q,max_node):
    W=tree.total[tree.root]
    lo,hi=max(max_node,(W+q-1)//q),W
    while lo<hi:
        mid=(lo+hi)//2
        if len(_minmax_probe(tree,mid))<q:
            hi=mid
        else:
            lo=mid+1
    return lo,_extend_cuts(tree,_minmax_probe(tree,lo),q)


def _extreme_bounds(tree,q,max_node):
    W=tree.total[tree.root]
    M,minmax=_minimum_maximum(tree,q,max_node)
    lo,hi=0,W//q
    while lo<hi:
        mid=(lo+hi+1)//2
        if _maxmin_probe(tree,mid)[1]>=q:
            lo=mid
        else:
            hi=mid-1
    m=lo
    maxmin=_maxmin_probe(tree,m)[0][:q-1]
    return M,m,minmax,maxmin


def minimum_range(root, parent, weights, q, *, epsilon=None, stats=None):
    """Exact range, or (1+epsilon) approximation for rational weights.

    Search lower-endpoint intervals; one infeasible enclosing window
    certifies that every candidate window within the interval is infeasible.
    """
    scaled,_ = _scale(weights)
    tree=WindowTree(root,parent,scaled)
    return _range_tree(tree,max(scaled.values()),q,epsilon=epsilon,stats=stats)


def _range_tree(tree,max_node,q,*,epsilon=None,stats=None):
    W=tree.total[tree.root]
    M,m,minmax,maxmin=_extreme_bounds(tree,q,max_node)
    devcuts=_maxdev_cuts(tree,max_node,q,(M,m,minmax,maxmin))
    partitions=[(cuts,_part_weights(tree,cuts)) for cuts in (minmax,maxmin,devcuts)]
    best,best_cuts=min(((max(p)-min(p),cuts) for cuts,p in partitions),
                       key=lambda pair:pair[0])
    D=max(abs(q*x-W) for x in partitions[-1][1])
    bound=max(M-m,(D+q-1)//q)
    if stats is not None:
        stats.update(lower_bound=bound,initial_upper=best,probes=0)

    eps=Fraction(str(epsilon)) if epsilon is not None else Fraction(0)
    if not 0<=eps<=1:
        raise ValueError("epsilon must be in [0, 1]")
    base=max(0,M-best)
    step=max(1,int(eps*bound))
    if stats is not None: stats['step']=step
    stack=[(0,(m-base)//step)]
    while stack and best>(1+eps)*bound:
        i,j=stack.pop()
        R=best-1
        i=max(i,-((base-M+R)//step))
        if i>j:
            continue
        a,b=base+i*step,base+j*step
        if a>b:
            continue
        # Max-deviation optimum rules out any window strictly inside
        # [mean-D, mean+D].
        left=(W-D)//q
        right=(W+D+q-1)//q-R
        if left+1<right and a<right and b>left:
            stack.extend(((i,min(j,(left-base)//step)),
                          (max(i,-((base-right)//step)),j)))
            continue
        if stats is not None: stats['probes']+=1
        cuts=tree.solve(q,a,b+R,True)
        if cuts is None:
            continue
        parts=_part_weights(tree,cuts)
        if i==j:
            # Finding one improvement does not exhaust this grid point.
            # Optimize its upper endpoint before discarding it.
            lo,hi=M,max(parts)
            while lo<hi:
                mid=(lo+hi)//2
                if stats is not None: stats['probes']+=1
                if tree.solve(q,a,mid):
                    hi=mid
                else:
                    lo=mid+1
            if lo<max(parts):
                cuts=tree.solve(q,a,lo,True)
                parts=_part_weights(tree,cuts)
        value=max(parts)-min(parts)
        if value<best:
            best,best_cuts=value,cuts
        if i<j:
            mid=(i+j)//2
            stack.extend(((i,mid),(mid+1,j)))
    return best_cuts
