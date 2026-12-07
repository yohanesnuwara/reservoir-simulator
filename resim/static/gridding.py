"""Corner-point grid from depth surfaces and map-view fault polygons, with vertical pillars.

The grid is a regular, rotated lattice of vertical pillars. Each column takes the top and base
surface at its own corners, and the zone between them is split into nz proportional layers.

Faults. Fault polygons outline, in map view, the gap a fault cuts in a surface (the strip between the
two cut-off lines). A face between two neighbouring columns is a fault face when the line between
their centres passes through a gap. The surfaces are first blanked inside the gaps and refilled from
each gap's own sides (LatticeSurface.blank(...).fill_nearest()), so the two columns of a fault face
take depths from opposite sides and the throw appears as a step. At a pillar, columns that are not
separated by a fault face share one corner depth (the surface at the pillar), so the grid is sealed
away from faults; columns that a fault separates each take the mean centre depth of their side's
columns around that pillar.

    frame = GridFrame(x0, y0, azimuth_deg=-12, nx=120, ny=140, dx=50, dy=50)
    fx, fy = fault_faces(frame, polygons)
    g = build_grid(frame, top, base, nz=40, fault_x=fx, fault_y=fy, active=mask)

Choices a case may change live in GridOptions (defaults below), not in the functions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grdecl import CornerPointGrid
from .polygons import push_outside, segments_cross


@dataclass
class GridOptions:
    min_thickness: float = 0.1       # m; columns thinner than this (top to base) are inactive
    crossing_step: float = 5.0       # m; spacing of the test points along a centre-to-centre line
    pillar_margin: float = 20.0      # m; COORD pillars reach this far above / below the surfaces
    fault_name: str = "F{:02d}"      # FAULTS name of the faces crossing polygon n (1-based)


@dataclass
class GridFrame:
    """Lattice of vertical pillars: pillar (j, i) = origin + i dx u_i + j dy u_j, where u_j points along
    azimuth_deg (clockwise from north) and u_i 90 degrees clockwise from it."""
    x0: float
    y0: float
    azimuth_deg: float
    nx: int
    ny: int
    dx: float
    dy: float

    @property
    def axes(self):
        a = np.radians(self.azimuth_deg)
        uj = np.array([np.sin(a), np.cos(a)])
        ui = np.array([np.cos(a), -np.sin(a)])
        return ui, uj

    def points(self, fi, fj):
        """Map x, y at fractional lattice positions (fi along i, fj along j), in pillar units."""
        ui, uj = self.axes
        fi, fj = np.asarray(fi, float), np.asarray(fj, float)
        return (self.x0 + fi * self.dx * ui[0] + fj * self.dy * uj[0],
                self.y0 + fi * self.dx * ui[1] + fj * self.dy * uj[1])

    def pillars(self):
        """x, y of the pillars, each (ny + 1, nx + 1)."""
        fj, fi = np.mgrid[0:self.ny + 1, 0:self.nx + 1]
        return self.points(fi, fj)

    def centres(self):
        """x, y of the column centres, each (ny, nx)."""
        fj, fi = np.mgrid[0:self.ny, 0:self.nx]
        return self.points(fi + 0.5, fj + 0.5)

    def locate(self, x, y):
        """Fractional (fi, fj) of map points; column = floor of each."""
        ui, uj = self.axes
        dx, dy = np.asarray(x, float) - self.x0, np.asarray(y, float) - self.y0
        return (dx * ui[0] + dy * ui[1]) / self.dx, (dx * uj[0] + dy * uj[1]) / self.dy

    @classmethod
    def covering(cls, x, y, azimuth_deg: float, dx: float, dy: float, pad: int = 1) -> "GridFrame":
        """The smallest frame at this azimuth and spacing that holds all points (x, y), plus pad
        columns on every side."""
        f = cls(0.0, 0.0, azimuth_deg, 1, 1, dx, dy)
        fi, fj = f.locate(x, y)
        i0, j0 = np.floor(fi.min()) - pad, np.floor(fj.min()) - pad
        i1, j1 = np.ceil(fi.max()) + pad, np.ceil(fj.max()) + pad
        x0, y0 = f.points(i0, j0)
        return cls(float(x0), float(y0), azimuth_deg, int(i1 - i0), int(j1 - j0), dx, dy)

    def crop(self, keep, pad: int = 1) -> "GridFrame":
        """The sub-frame around the columns where keep (ny, nx) is True, plus pad columns."""
        jj, ii = np.nonzero(keep)
        i0, j0 = max(ii.min() - pad, 0), max(jj.min() - pad, 0)
        i1, j1 = min(ii.max() + 1 + pad, self.nx), min(jj.max() + 1 + pad, self.ny)
        x0, y0 = self.points(i0, j0)
        return GridFrame(float(x0), float(y0), self.azimuth_deg, int(i1 - i0), int(j1 - j0), self.dx, self.dy), \
            (slice(j0, j1), slice(i0, i1))


def fault_faces(frame: GridFrame, polygons, opts: GridOptions | None = None):
    """Index of the polygon each column face crosses, or -1: fault_x (ny, nx - 1) for the faces between
    columns (j, i) and (j, i + 1), fault_y (ny - 1, nx) for those between (j, i) and (j + 1, i).

    A column whose centre lies inside a gap is first moved to its own side of the gap (the nearer
    outline), so it is separated only from the columns on the other side, not from all four."""
    opts = opts or GridOptions()
    cx, cy = push_outside(polygons, *frame.centres())
    fx = segments_cross(polygons, cx[:, :-1], cy[:, :-1], cx[:, 1:], cy[:, 1:], opts.crossing_step)
    fy = segments_cross(polygons, cx[:-1], cy[:-1], cx[1:], cy[1:], opts.crossing_step)
    return fx.reshape(frame.ny, frame.nx - 1), fy.reshape(frame.ny - 1, frame.nx)


def column_corners(frame: GridFrame, surface, fault_x, fault_y):
    """Depth of a surface at the four corners of every column, (ny, nx, 2, 2) indexed [j, i, jy, ix].

    surface: anything with sample(x, y) (gaps already refilled from their sides). Away from faults a
    pillar's columns share the surface depth at the pillar; where fault faces meet a pillar, each
    group of columns connected around it without crossing a fault takes its mean centre depth."""
    ny, nx = frame.ny, frame.nx
    px, py = frame.pillars()
    zp = surface.sample(px, py)                       # (ny + 1, nx + 1)
    cx, cy = frame.centres()
    zc = surface.sample(cx, cy)                       # (ny, nx)
    out = np.empty((ny, nx, 2, 2))
    # default: every corner takes its pillar's depth
    out[:, :, 0, 0] = zp[:-1, :-1]
    out[:, :, 0, 1] = zp[:-1, 1:]
    out[:, :, 1, 0] = zp[1:, :-1]
    out[:, :, 1, 1] = zp[1:, 1:]
    fx, fy = fault_x >= 0, fault_y >= 0
    # Pillars with a fault face, or with no surface value, take group means. Around pillar (J, I):
    # SW = (J-1, I-1), SE = (J-1, I), NE = (J, I), NW = (J, I-1); the ring faces are
    # SW|SE = fx[J-1, I-1], SE|NE = fy[J-1, I], NW|NE = fx[J, I-1], SW|NW = fy[J-1, I-1].
    ring = [(-1, -1, 1, 1), (-1, 0, 1, 0), (0, 0, 0, 0), (0, -1, 0, 1)]     # (dj, di, jy, ix) per ring cell
    edges = [(0, 1, "x", -1, -1), (1, 2, "y", -1, 0), (3, 2, "x", 0, -1), (0, 3, "y", -1, -1)]
    for J in range(ny + 1):
        for I in range(nx + 1):
            faulted = False
            for _a, _b, kind, dj, di in edges:
                j, i = J + dj, I + di
                arr = fx if kind == "x" else fy
                if 0 <= j < arr.shape[0] and 0 <= i < arr.shape[1] and arr[j, i]:
                    faulted = True
            if not faulted and np.isfinite(zp[J, I]):
                continue
            cells = [(J + dj, I + di, jy, ix) if 0 <= J + dj < ny and 0 <= I + di < nx else None
                     for dj, di, jy, ix in ring]
            parent = list(range(4))

            def find(a):
                while parent[a] != a:
                    a = parent[a]
                return a
            for a, b, kind, dj, di in edges:
                if cells[a] is None or cells[b] is None:
                    continue
                arr = fx if kind == "x" else fy
                if not arr[J + dj, I + di]:
                    parent[find(a)] = find(b)
            groups = {}
            for n, c in enumerate(cells):
                if c is not None:
                    groups.setdefault(find(n), []).append(c)
            for members in groups.values():
                vals = [zc[j, i] for j, i, _, _ in members if np.isfinite(zc[j, i])]
                z = float(np.mean(vals)) if vals else np.nan
                for j, i, jy, ix in members:
                    out[j, i, jy, ix] = z
    return out


def build_grid(frame: GridFrame, top, base, nz: int, fault_x, fault_y, active=None,
               opts: GridOptions | None = None) -> CornerPointGrid:
    """The corner-point grid between surfaces top and base (each with sample(x, y), gaps refilled),
    in nz proportional layers. active (ny, nx) bool limits the active columns (default: all with
    both surfaces). Faces in fault_x / fault_y (from fault_faces) become FAULTS records."""
    opts = opts or GridOptions()
    ny, nx = frame.ny, frame.nx
    zt = column_corners(frame, top, fault_x, fault_y)
    zb = column_corners(frame, base, fault_x, fault_y)
    ok = np.isfinite(zt).all(axis=(2, 3)) & np.isfinite(zb).all(axis=(2, 3))
    zt = np.where(np.isfinite(zt), zt, 0.0)
    zb = np.where(np.isfinite(zb), zb, zt)
    zb = np.maximum(zb, zt)                                     # crossing surfaces pinch out
    thick = (zb - zt).mean(axis=(2, 3))
    col = ok & (thick >= opts.min_thickness)
    if active is not None:
        col &= np.asarray(active, bool)

    f = np.arange(nz + 1) / nz                                  # proportional layering
    zl = zt[None] + f[:, None, None, None, None] * (zb - zt)[None]   # (nz + 1, ny, nx, 2, 2)
    zcorn = np.empty((nz, 2, ny, 2, nx, 2))
    zcorn[:, 0] = zl[:-1].transpose(0, 1, 3, 2, 4)
    zcorn[:, 1] = zl[1:].transpose(0, 1, 3, 2, 4)

    px, py = frame.pillars()
    lo = float(np.min(zt[col])) - opts.pillar_margin if col.any() else 0.0
    hi = float(np.max(zb[col])) + opts.pillar_margin if col.any() else 1.0
    coord = np.stack([px, py, np.full_like(px, lo), px, py, np.full_like(px, hi)], axis=-1)

    faults = []
    for arr, face in ((fault_x, "X"), (fault_y, "Y")):
        for j, i in zip(*np.nonzero(arr >= 0)):
            a = (j, i)
            b = (j, i + 1) if face == "X" else (j + 1, i)
            if col[a] or col[b]:
                faults.append((opts.fault_name.format(int(arr[j, i]) + 1), i + 1, i + 1, j + 1, j + 1, 1, nz, face))
    faults.sort()
    actnum = np.broadcast_to(col, (nz, ny, nx)).copy()
    return CornerPointGrid(nx=nx, ny=ny, nz=nz, coord=coord, zcorn=zcorn, actnum=actnum, faults=faults)


def connected_columns(ok, seeds, fault_x=None, fault_y=None):
    """Columns where ok (ny, nx) is True that connect to any seed column (j, i) through neighbouring
    columns, never across a fault face (fault_x / fault_y >= 0). Returns a bool (ny, nx)."""
    ok = np.asarray(ok, bool)
    ny, nx = ok.shape
    fx = np.zeros((ny, nx - 1), bool) if fault_x is None else fault_x >= 0
    fy = np.zeros((ny - 1, nx), bool) if fault_y is None else fault_y >= 0
    out = np.zeros_like(ok)
    stack = [(j, i) for j, i in seeds if 0 <= j < ny and 0 <= i < nx and ok[j, i]]
    for j, i in stack:
        out[j, i] = True
    while stack:
        j, i = stack.pop()
        for jj, ii, blocked in ((j, i + 1, i + 1 >= nx or fx[j, i]), (j, i - 1, i < 1 or fx[j, i - 1]),
                                (j + 1, i, j + 1 >= ny or fy[j, i]), (j - 1, i, j < 1 or fy[j - 1, i])):
            if not blocked and ok[jj, ii] and not out[jj, ii]:
                out[jj, ii] = True
                stack.append((jj, ii))
    return out


def fault_blocks(col, fault_x, fault_y):
    """Label (ny, nx) of the blocks that faults close off among the columns col: columns connected
    without crossing a fault face share a label; labels are 1 (largest) upwards, 0 outside col."""
    col = np.asarray(col, bool)
    lab = np.zeros(col.shape, int)
    sizes, n = [], 0
    for j, i in zip(*np.nonzero(col)):
        if lab[j, i]:
            continue
        n += 1
        reg = connected_columns(col & (lab == 0), [(j, i)], fault_x, fault_y)
        lab[reg] = n
        sizes.append(int(reg.sum()))
    rank = np.empty(n + 1, int)
    rank[0] = 0
    rank[1:][np.argsort(-np.array(sizes), kind="stable")] = np.arange(1, n + 1)
    return rank[lab]
