"""Memory-mapped D8 direction/total arrays for the existing skeleton solvers."""
import mmap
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
    def __getitem__(self, v):
        for d in range(8):
            c = self.neighbor(v,d)
            if c != -1 and self.directions[c] == (d+4)%8:
                yield c


class RasterFlowTree(WindowTree):
    """Open arrays produced by raster_accum; trust its validated metadata."""
    def __init__(self, rows, cols, directions, totals, *, root, max_weight):
        n = rows*cols
        if n <= 0 or Path(directions).stat().st_size != n or Path(totals).stat().st_size != 8*n:
            raise ValueError("raster file size mismatch")
        with open(directions,"rb") as f:
            self._directions = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        with open(totals,"rb") as f:
            self._totals = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        self.total = memoryview(self._totals).cast("Q")
        self.parent = _RasterParent(rows,cols,self._directions)
        self.children = _RasterChildren(rows,cols,self._directions)
        self.root, self.max_weight = root, max_weight
        if self.parent[root] != -1:
            raise ValueError("invalid root metadata")

    def close(self):
        self.total.release()
        self._totals.close()
        self._directions.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
