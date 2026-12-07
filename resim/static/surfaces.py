"""Depth surfaces on a regular (rotated) lattice, such as interpreted seismic horizons.

A LatticeSurface holds depth on the (inline, crossline) lattice of a seismic survey, with the affine
map between lattice index and map (x, y). It samples depth anywhere by bilinear interpolation.

    s = read_ilxl_xyz("Hugin_Top.dat")          # rows "IL,XL,X,Y,Z" (header and text lines skipped)
    s.sample(x, y)                              # depth at map points, NaN outside or in holes
    s.blank(polygons).fill_nearest()            # cut fault gaps out, then refill each gap node from
                                                # the nearest node outside it (its own side)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

_ROW = re.compile(r"^\s*-?\d")


@dataclass
class LatticeSurface:
    name: str
    il0: int
    xl0: int
    z: np.ndarray            # (n_il, n_xl) depth, NaN where missing
    fwd: np.ndarray          # (2, 3): [il, xl] = fwd @ [x, y, 1]
    inv: np.ndarray          # (2, 3): [x, y] = inv @ [il, xl, 1]

    @classmethod
    def from_points(cls, il, xl, x, y, z, name: str = "", max_residual: float = 1.0) -> "LatticeSurface":
        """Build from scattered lattice points (integer il, xl). The affine (il, xl) -> (x, y) is fitted
        to the points; a residual above max_residual (m) means the points are not on one lattice."""
        il, xl, x, y, z = (np.asarray(a, float) for a in (il, xl, x, y, z))
        il0, xl0 = int(il.min()), int(xl.min())
        grid = np.full((int(il.max()) - il0 + 1, int(xl.max()) - xl0 + 1), np.nan)
        grid[il.astype(int) - il0, xl.astype(int) - xl0] = z
        # Fit (il, xl) -> (x, y), which is well conditioned, then invert it exactly. Fitting the other
        # way on raw UTM values (~1e6) is ill-conditioned.
        A = np.c_[il, xl, np.ones_like(x)]
        inv = np.linalg.lstsq(A, np.c_[x, y], rcond=None)[0].T
        resid = np.hypot(*(inv @ A.T - np.vstack([x, y])))
        if resid.max() > max_residual:
            raise ValueError(f"{name}: (il, xl) -> (x, y) is not affine (max residual {resid.max():.1f} m)")
        m_inv = np.linalg.inv(inv[:, :2])
        fwd = np.c_[m_inv, -m_inv @ inv[:, 2]]
        return cls(name, il0, xl0, grid, fwd, inv)

    # ------------------------------------------------------------------ geometry
    def index(self, x, y):
        """Fractional lattice index (il - il0, xl - xl0) of map points."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        return (self.fwd[0, 0] * x + self.fwd[0, 1] * y + self.fwd[0, 2] - self.il0,
                self.fwd[1, 0] * x + self.fwd[1, 1] * y + self.fwd[1, 2] - self.xl0)

    def lattice_xyz(self):
        """X, Y, Z of every lattice node, each (n_il, n_xl); Z is NaN where missing."""
        n0, n1 = self.z.shape
        il, xl = np.meshgrid(np.arange(n0) + self.il0, np.arange(n1) + self.xl0, indexing="ij")
        x = self.inv[0, 0] * il + self.inv[0, 1] * xl + self.inv[0, 2]
        y = self.inv[1, 0] * il + self.inv[1, 1] * xl + self.inv[1, 2]
        return x, y, self.z

    @property
    def spacing(self):
        """Node spacing (m) along il and along xl."""
        return float(np.hypot(*self.inv[:, 0])), float(np.hypot(*self.inv[:, 1]))

    def sample(self, x, y):
        """Bilinear depth at map points (x, y); NaN outside the lattice or next to a missing node."""
        a, b = self.index(x, y)
        n0, n1 = self.z.shape
        i0, j0 = np.floor(a).astype(int), np.floor(b).astype(int)
        ok = (i0 >= 0) & (j0 >= 0) & (i0 < n0 - 1) & (j0 < n1 - 1)
        i0c, j0c = np.clip(i0, 0, n0 - 2), np.clip(j0, 0, n1 - 2)
        fa, fb = a - i0c, b - j0c
        z = (self.z[i0c, j0c] * (1 - fa) * (1 - fb) + self.z[i0c + 1, j0c] * fa * (1 - fb)
             + self.z[i0c, j0c + 1] * (1 - fa) * fb + self.z[i0c + 1, j0c + 1] * fa * fb)
        return np.where(ok, z, np.nan)

    # ------------------------------------------------------------------ editing
    def blank(self, polygons) -> "LatticeSurface":
        """A copy with every node inside any of the polygons set to NaN (e.g. fault gaps)."""
        from .polygons import in_polygons
        x, y, _ = self.lattice_xyz()
        return replace(self, z=np.where(in_polygons(polygons, x, y), np.nan, self.z))

    def fill_nearest(self, max_distance: float | None = None, only=None) -> "LatticeSurface":
        """A copy with each missing node given the depth of the nearest node that has one (in lattice
        distance). In a blanked fault gap each node so takes the depth of its own side, and the throw
        is a step at the middle of the gap. Nodes farther than max_distance (m) from any data stay NaN;
        with only (a bool lattice mask), only those nodes are filled."""
        from scipy.ndimage import distance_transform_edt
        miss = ~np.isfinite(self.z)
        if not miss.any():
            return replace(self, z=self.z.copy())
        s0, s1 = self.spacing
        d, (ia, ib) = distance_transform_edt(miss, sampling=(s0, s1), return_indices=True)
        z = self.z[ia, ib]
        if max_distance is not None:
            z = np.where(d > max_distance, np.nan, z)
        if only is not None:
            z = np.where(np.asarray(only, bool) | ~miss, z, np.nan)
        return replace(self, z=z)

    def fill_gaps(self, polygons) -> "LatticeSurface":
        """Blank the nodes inside the polygons (fault gaps) and refill only those, each from the nearest
        node outside every gap (its own side). Holes elsewhere (outside the interpretation) stay NaN."""
        from .polygons import in_polygons
        x, y, _ = self.lattice_xyz()
        gap = in_polygons(polygons, x, y)
        return replace(self, z=np.where(gap, np.nan, self.z)).fill_nearest(only=gap)


def read_ilxl_xyz(path, name: str | None = None, columns=(0, 1, 2, 3, 4), sep: str = ",") -> LatticeSurface:
    """Read a horizon exported as rows of inline, crossline, x, y, depth (e.g. an OpenWorks or Petrel
    ASCII export). Lines that do not start with a number are skipped. columns gives the positions
    of (il, xl, x, y, z) in each row."""
    path = Path(path)
    with open(path, errors="replace") as fh:
        rows = [ln.split(sep) for ln in fh if _ROW.match(ln)]
    a = np.array([[r[c] for c in columns] for r in rows], dtype=float)
    return LatticeSurface.from_points(*a.T, name=name or path.stem)
