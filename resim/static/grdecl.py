"""Eclipse GRDECL corner-point grids: read and write COORD / ZCORN / ACTNUM / FAULTS and properties.

Usage:
    from resim.static.grdecl import CornerPointGrid, write_grdecl
    g = CornerPointGrid.from_files("GRID.grdecl", props=["PHIF_NW", "KLOGH_NW"])
    g.props["PORO"]           # (nz, ny, nx) array
    g.corners()               # X, Y, Z of every cell corner, (nz, 2, ny, 2, nx, 2)
    g.to_pyvista()            # pyvista.UnstructuredGrid of the active cells (needs pyvista)
    write_grdecl(g, "OUT.grdecl", header="written by ...")
    write_property("PORO.grdecl", "PORO", values, note="...")
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Keywords whose payload is a list of numbers terminated by "/".
NUMERIC_KEYWORDS = {
    "COORD", "ZCORN", "ACTNUM", "PORO", "PERMX", "PERMY", "PERMZ", "NTG", "SWL", "SWCR",
    "SWATINIT", "FIPNUM", "EQLNUM", "PVTNUM", "SATNUM", "FLUXNUM", "MULTNUM", "KRW", "SORW",
}
INTEGER_KEYWORDS = {"ACTNUM", "FIPNUM", "EQLNUM", "PVTNUM", "SATNUM", "FLUXNUM", "MULTNUM"}

_COMMENT = re.compile(r"--.*")
_KEYWORD = re.compile(r"^([A-Z][A-Z0-9_]{0,7})\s*$")


def _parse_numbers(text: str) -> np.ndarray:
    """Parse whitespace-separated numbers, expanding Eclipse 'n*value' repeats."""
    if "*" not in text:
        return np.array(text.split(), dtype=float)
    out = []
    for tok in text.split():
        if "*" in tok:
            n, v = tok.split("*")
            out.extend([float(v)] * int(n))
        else:
            out.append(float(tok))
    return np.array(out, dtype=float)


def read_grdecl(path: str | Path) -> dict:
    """Read a GRDECL file into {keyword: payload}.

    Numeric keywords (the known ones, and any other whose payload parses as numbers) become 1-D
    numpy arrays; SPECGRID / MAPAXES become small arrays;
    FAULTS becomes a list of (name, i1, i2, j1, j2, k1, k2, face) tuples (1-based indices).
    """
    data: dict = {}
    keyword, buf = None, []

    def flush():
        if keyword is None:
            return
        body = " ".join(buf)
        if keyword in NUMERIC_KEYWORDS:
            arr = _parse_numbers(body.split("/")[0])
            data[keyword] = arr.astype(int) if keyword in INTEGER_KEYWORDS else arr
        elif keyword == "SPECGRID":
            data[keyword] = np.array(body.split("/")[0].split()[:3], dtype=int)
        elif keyword == "MAPAXES":
            data[keyword] = np.array(body.split("/")[0].split()[:6], dtype=float).reshape(3, 2)
        elif keyword == "FAULTS":
            recs = data.setdefault("FAULTS", [])
            for rec in body.split("/"):
                tok = rec.replace("'", " ").split()
                if len(tok) >= 8:
                    recs.append((tok[0], *map(int, tok[1:7]), tok[7].upper()))
        else:                                 # any other keyword: kept if its payload is numeric
            try:
                data[keyword] = _parse_numbers(body.split("/")[0])
            except ValueError:
                pass

    with open(path, "r", errors="replace") as fh:
        for raw in fh:
            line = _COMMENT.sub("", raw).strip()
            if not line:
                continue
            m = _KEYWORD.match(line)
            if m and not line[0].isdigit():
                flush()
                keyword, buf = m.group(1), []
            elif keyword is not None:
                buf.append(line)
    flush()
    return data


@dataclass
class CornerPointGrid:
    nx: int
    ny: int
    nz: int
    coord: np.ndarray          # (ny+1, nx+1, 6) pillar top/bottom xyz
    zcorn: np.ndarray          # (nz, 2, ny, 2, nx, 2)
    actnum: np.ndarray         # (nz, ny, nx) bool
    mapaxes: np.ndarray | None = None
    props: dict = field(default_factory=dict)
    faults: list = field(default_factory=list)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_files(cls, grid_file, props=(), actnum_file=None, fault_files=()):
        d = read_grdecl(grid_file)
        nx, ny, nz = d["SPECGRID"]
        g = cls(
            nx=nx, ny=ny, nz=nz,
            coord=d["COORD"].reshape(ny + 1, nx + 1, 6),
            zcorn=d["ZCORN"].reshape(nz, 2, ny, 2, nx, 2),
            actnum=d.get("ACTNUM", np.ones(nx * ny * nz, int)).reshape(nz, ny, nx) > 0,
            mapaxes=d.get("MAPAXES"),
            faults=list(d.get("FAULTS", [])),
        )
        if actnum_file:
            g.actnum = read_grdecl(actnum_file)["ACTNUM"].reshape(nz, ny, nx) > 0
        for f in fault_files:
            g.faults += read_grdecl(f).get("FAULTS", [])
        for f in props:
            for kw, arr in read_grdecl(f).items():
                if isinstance(arr, np.ndarray) and arr.size == nx * ny * nz:
                    g.props[kw] = arr.reshape(nz, ny, nx)
        return g

    @property
    def shape(self):
        return (self.nz, self.ny, self.nx)

    # ------------------------------------------------------------------ geometry
    def to_world(self, x, y):
        """Local grid xy -> map (UTM) xy using MAPAXES (identity if absent)."""
        if self.mapaxes is None:
            return x, y
        p_y, origin, p_x = self.mapaxes
        ux = (p_x - origin) / np.linalg.norm(p_x - origin)
        uy = (p_y - origin) / np.linalg.norm(p_y - origin)
        return origin[0] + x * ux[0] + y * uy[0], origin[1] + x * ux[1] + y * uy[1]

    def corners(self, world=True):
        """X, Y, Z (depth, positive down) of all cell corners, each (nz, 2, ny, 2, nx, 2).

        Corner (k, kz, j, jy, i, ix) sits on pillar (j + jy, i + ix) at depth zcorn[...]
        and is placed on the pillar line by linear interpolation in z.
        """
        nx, ny = self.nx, self.ny
        pi = (np.arange(2 * nx) + 1) // 2           # pillar index along i for each corner column
        pj = (np.arange(2 * ny) + 1) // 2
        P = self.coord[pj][:, pi]                   # (2ny, 2nx, 6)
        x1, y1, z1, x2, y2, z2 = np.moveaxis(P, -1, 0)
        Z = self.zcorn.reshape(2 * self.nz, 2 * ny, 2 * nx)
        dz = z2 - z1
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(np.abs(dz) > 1e-9, (Z - z1) / dz, 0.0)
        X = x1 + t * (x2 - x1)
        Y = y1 + t * (y2 - y1)
        if world:
            X, Y = self.to_world(X, Y)
        shp = (self.nz, 2, ny, 2, nx, 2)
        return X.reshape(shp), Y.reshape(shp), Z.reshape(shp)

    def cell_centers(self, world=True):
        X, Y, Z = self.corners(world)
        return tuple(a.mean(axis=(1, 3, 5)) for a in (X, Y, Z))

    def top_depth(self):
        """Depth of each cell's top face centre, (nz, ny, nx)."""
        return self.zcorn[:, 0].mean(axis=(2, 4))

    def thickness(self):
        return self.zcorn[:, 1].mean(axis=(2, 4)) - self.zcorn[:, 0].mean(axis=(2, 4))

    # ------------------------------------------------------------------ export
    def to_pyvista(self, mask=None, z_exaggeration=1.0):
        """Active cells as a pyvista UnstructuredGrid of hexahedra; z = -depth * exaggeration."""
        import pyvista as pv

        mask = self.actnum if mask is None else (mask & self.actnum)
        X, Y, Z = self.corners(world=True)
        # (nz,2,ny,2,nx,2) -> (nz,ny,nx, kz,jy,ix)
        def per_cell(a):
            return a.transpose(0, 2, 4, 1, 3, 5)[mask]          # (n, 2, 2, 2)
        cx, cy, cz = per_cell(X), per_cell(Y), per_cell(-Z * z_exaggeration)
        # VTK hexahedron order, as (kz, jy, ix)
        order = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
                 (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)]
        pts = np.stack([np.stack([c[:, a, b, d] for (a, b, d) in order], axis=1)
                        for c in (cx, cy, cz)], axis=-1)            # (n, 8, 3)
        n = pts.shape[0]
        cells = np.hstack([np.full((n, 1), 8), np.arange(8 * n).reshape(n, 8)]).ravel()
        grid = pv.UnstructuredGrid(cells, np.full(n, pv.CellType.HEXAHEDRON, np.uint8),
                                   pts.reshape(-1, 3))
        kk, jj, ii = np.nonzero(mask)
        grid.cell_data["I"], grid.cell_data["J"], grid.cell_data["K"] = ii + 1, jj + 1, kk + 1
        grid.cell_data["DEPTH"] = Z.mean(axis=(1, 3, 5))[mask]
        for name, arr in self.props.items():
            grid.cell_data[name] = arr[mask]
        return grid


# ---------------------------------------------------------------------- writing
def _write_rows(fh, values, per_line: int, fmt: str) -> None:
    v = np.asarray(values).ravel()
    n = len(v) // per_line * per_line
    if n:
        np.savetxt(fh, v[:n].reshape(-1, per_line), fmt=fmt)
    if len(v) > n:
        np.savetxt(fh, v[n:][None], fmt=fmt)


def write_grdecl(g: CornerPointGrid, path, header: str = "") -> None:
    """Write g as a GRDECL file: SPECGRID, COORD, ZCORN, ACTNUM and, if g has any, FAULTS.
    COORD is written in the same frame as g.coord (MAPAXES is written when g has one)."""
    with open(path, "w") as fh:
        for line in header.splitlines():
            fh.write(f"-- {line}\n")
        fh.write(f"SPECGRID\n{g.nx} {g.ny} {g.nz} 1 F /\n\n")
        if g.mapaxes is not None:
            fh.write("MAPAXES\n" + " ".join(f"{v:.3f}" for v in np.asarray(g.mapaxes).ravel()) + " /\n\n")
        fh.write("COORD\n")
        _write_rows(fh, g.coord, 6, "%.3f")
        fh.write("/\n\nZCORN\n")
        _write_rows(fh, g.zcorn, 8, "%.3f")
        fh.write("/\n\nACTNUM\n")
        _write_rows(fh, g.actnum.astype(int), 20, "%d")
        fh.write("/\n")
        if g.faults:
            fh.write("\nFAULTS\n")
            for name, i1, i2, j1, j2, k1, k2, face in g.faults:
                fh.write(f"'{name}' {i1} {i2} {j1} {j2} {k1} {k2} '{face}' /\n")
            fh.write("/\n")


def write_property(path, keyword: str, values, note: str = "", fmt: str = "%.5g") -> None:
    """Write one cell property (nz, ny, nx) as a GRDECL keyword, ten values per line."""
    with open(path, "w") as fh:
        for line in note.splitlines():
            fh.write(f"-- {line}\n")
        fh.write(f"{keyword}\n")
        _write_rows(fh, values, 10, fmt)
        fh.write("/\n")
