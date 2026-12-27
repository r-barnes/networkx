"""Array-backed ordinary flow accumulation, independent of NetworkX."""
from array import array
from scalable import WindowTree, _maxdev_tree, _range_tree, _maxdev_cuts
from additive_fast import _additive_tree


class _Children:
    def __init__(self, first, next_):
        self.first=first
        self.next=next_

    def __getitem__(self,v):
        c=self.first[v]
        while c!=-1:
            yield c
            c=self.next[c]


class CompactFlowTree(WindowTree):
    """Parent indices, one -1 outlet, nonnegative integer local contributions.

    Uses unsigned 64-bit accumulation totals; overflows raise OverflowError.
    Cell indices are signed 32-bit. No Python object per vertex or edge.
    """
    def __init__(self,parent,local=None,*,scale=1):
        if not isinstance(parent,array) or parent.typecode!='i':
            parent=array('i',parent)
        n=len(parent)
        if n==0 or n>2**31-1 or scale<1:
            raise ValueError("invalid tree size or scale")
        if local is not None and len(local)!=n:
            raise ValueError("local weights must match the parent array")
        self.parent=parent
        first=array('i',[-1])*n
        next_=array('i',[-1])*n
        root=-1
        for v,u in enumerate(parent):
            if u==-1:
                if root!=-1:
                    raise ValueError("multiple outlets")
                root=v
            elif 0<=u<n and u!=v:
                next_[v]=first[u]
                first[u]=v
            else:
                raise ValueError("invalid parent index")
        if root==-1:
            raise ValueError("no outlet")
        self.root=root
        self.children=_Children(first,next_)
        order=array('i',[root])
        for v in order:
            order.extend(self.children[v])
        if len(order)!=n:
            raise ValueError("not a single-outlet tree")
        accumulation=array('Q',[1])*n if local is None else array('Q',local)
        total=array('Q',[0])*n
        max_weight=0
        for v in reversed(order):
            w=accumulation[v]
            total[v]+=scale*w
            max_weight=max(max_weight,w*scale)
            u=parent[v]
            if u!=-1:
                accumulation[u]+=w
                total[u]+=total[v]
        self.total=total
        self.max_weight=max_weight
        self.scale=scale


def max_absolute_deviation(parent,q,local=None):
    """Exact maximum deviation for ordinary flow accumulation."""
    if not 1<=q<=len(parent):
        raise ValueError("invalid partition count")
    tree=CompactFlowTree(parent,local)
    return _maxdev_cuts(tree,tree.max_weight,q)


def minimum_range(parent,q,local=None,*,epsilon=None,stats=None):
    if not 1<=q<=len(parent):
        raise ValueError("invalid partition count")
    tree=CompactFlowTree(parent,local)
    return _range_tree(tree,tree.max_weight,q,epsilon=epsilon,stats=stats)


def minimum_additive(parent,q,local=None,*,squared=False,epsilon=None,stats=None):
    if not 1<=q<=len(parent):
        raise ValueError("invalid partition count")
    tree=CompactFlowTree(parent,local)
    return _additive_tree(tree,tree.max_weight,q,squared=squared,epsilon=epsilon,stats=stats)
