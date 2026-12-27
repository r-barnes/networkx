"""Memory-mapped D8 direction/total arrays for the existing skeleton solvers."""
import mmap
from functools import lru_cache
from pathlib import Path

from scalable import WindowTree

OFFSETS = ((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))


class _RasterLinks:
    def __init__(self, rows, cols, directions):
        self.rows, self.cols = rows, cols
        self.directions = directions

    def neighbor(self, v, d):
        r, c = divmod(v, self.cols)
        dr, dc = OFFSETS[d]
        r, c = r+dr, c+dc
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return r*self.cols+c
        return -1


class _RasterParent(_RasterLinks):
    def __getitem__(self, v):
        if not 0 <= v < len(self.directions):
            raise IndexError(v)
        d = self.directions[v]
        return -1 if d == 8 else self.neighbor(v,d)


class _RasterChildren(_RasterLinks):
    def __init__(self, rows, cols, directions, cache_size):
        super().__init__(rows,cols,directions)
        self._cached = lru_cache(maxsize=cache_size)(self._collect)

    def _collect(self, v):
        r,c = divmod(v,self.cols)
        result=[]
        for d,(dr,dc) in enumerate(OFFSETS):
            rr,cc=r+dr,c+dc
            if 0<=rr<self.rows and 0<=cc<self.cols:
                u=rr*self.cols+cc
                if self.directions[u]==(d+4)%8:
                    result.append(u)
        return tuple(result)

    def __getitem__(self, v):
        return self._cached(v)

    def clear(self):
        self._cached.cache_clear()


class RasterFlowTree(WindowTree):
    """Open arrays produced by raster_accum; trust its validated metadata."""
    def __init__(self, rows, cols, directions, totals, *, root, max_weight, cache_size=131072):
        n = rows*cols
        if n <= 0 or Path(directions).stat().st_size != n or Path(totals).stat().st_size != 8*n:
            raise ValueError("raster file size mismatch")
        with open(directions,"rb") as f:
            self._directions = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        with open(totals,"rb") as f:
            self._totals = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        self.total = memoryview(self._totals).cast("Q")
        self.parent = _RasterParent(rows,cols,self._directions)
        self.children = _RasterChildren(rows,cols,self._directions,cache_size)
        self.root, self.max_weight = root, max_weight
        if self.parent[root] != -1:
            raise ValueError("invalid root metadata")

    def close(self):
        self.children.clear()
        self.total.release()
        self._totals.close()
        self._directions.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
