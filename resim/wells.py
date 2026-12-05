"""Well definitions (Peaceman well index) and well controls."""
from dataclasses import dataclass, field

import numpy as np

from .units import DARCY

PRODUCER_MODES = ("orat", "wrat", "grat", "lrat", "bhp")
INJECTOR_MODES = ("rate", "bhp")


@dataclass
class Control:
    """Control of one well for one report step (internal units).

    mode:   producers 'orat' | 'wrat' | 'grat' | 'lrat' | 'bhp'
            injectors 'rate' (surface rate of the injected fluid) | 'bhp'
    target: rate [sm3/d] for rate modes, pressure [bar] for 'bhp'
    bhp_limit: minimum BHP for producers / maximum BHP for injectors
    """
    mode: str = "bhp"
    target: float = 0.0
    bhp_limit: float = None
    open: bool = True


@dataclass
class Well:
    name: str
    kind: str                      # 'producer' | 'injector'
    fluid: str                     # injected fluid for injectors: 'water' | 'gas'
    cells: np.ndarray
    wi: np.ndarray                 # well index per perforation [rm3.cP/(d.bar)]
    ref_depth: float
    i: int = 0
    j: int = 0
    layers: list = field(default_factory=list)
    shut_t: np.ndarray = None      # per perforation: closed from this time on (days since start; inf = never)
    shut_keep: np.ndarray = None   # per perforation: share of its WI left open after shut_t (0: closed)
    vapour_wgr: float = 0.0        # water carried as vapour in the produced gas, condensing at surface (internal
                                   # water volume per gas volume); added to the reported water, not to the flow

    @property
    def is_producer(self):
        return self.kind == "producer"


def peaceman_wi(grid, c, rw, skin, direction=None, length=None):
    """Peaceman well index of the completed cells c.

    direction: per cell 'z' (vertical, the default), 'x' or 'y' (horizontal along that grid axis). The index uses
    the two permeabilities and cell sizes across the well; horizontal permeabilities carry the NTG as in the
    transmissibilities. length: open length in each cell (default the full cell along the direction; for 'z' the net
    thickness dz * NTG)."""
    c = np.asarray(c, np.int64)
    direction = np.array(["z"] * c.size if direction is None else list(direction))
    out = np.zeros(c.size)
    for d in ("x", "y", "z"):
        m = direction == d
        if not m.any():
            continue
        cc = c[m]
        ntg = grid.ntg[cc]
        if d == "z":
            k1, k2, d1, d2, full = grid.kx[cc], grid.ky[cc], grid.dx[cc], grid.dy[cc], grid.dz[cc] * ntg
        elif d == "x":
            k1, k2, d1, d2, full = grid.ky[cc] * ntg, grid.kz[cc], grid.dy[cc], grid.dz[cc], grid.dx[cc]
        else:
            k1, k2, d1, d2, full = grid.kx[cc] * ntg, grid.kz[cc], grid.dx[cc], grid.dz[cc], grid.dy[cc]
        h = full if length is None else np.where(np.isnan(np.asarray(length, float)[m]), full,
                                                  np.asarray(length, float)[m])
        ratio = np.sqrt(k2 / k1)
        re = 0.28 * np.sqrt(ratio * d1 ** 2 + d2 ** 2 / ratio) / (ratio ** 0.5 + ratio ** -0.5)
        out[m] = DARCY * 2.0 * np.pi * np.sqrt(k1 * k2) * h / (np.log(re / rw) + skin)
    return out


def _completions(name, w, grid):
    """Cells of a well: either 'completions' (a list of {i, j, k, dir, length} or [i, j, k(, dir(, length))],
    1-based, for deviated and horizontal wells; a dict may add 'shut: YYYY-MM-DD', closed from that date on) or a
    vertical column 'i', 'j', 'perforations'."""
    if "completions" in w:
        cells, dirs, lengths, layers = [], [], [], []
        for e in w["completions"]:
            if isinstance(e, dict):
                i, j, k = int(e["i"]), int(e["j"]), int(e["k"])
                d, ln = str(e.get("dir", "z")).lower(), e.get("length")
            else:
                i, j, k = int(e[0]), int(e[1]), int(e[2])
                d = str(e[3]).lower() if len(e) > 3 else "z"
                ln = e[4] if len(e) > 4 else None
            if not (1 <= i <= grid.nx and 1 <= j <= grid.ny and 1 <= k <= grid.nz):
                raise ValueError("Well %s: completion (%d, %d, %d) is outside the grid" % (name, i, j, k))
            if d not in ("x", "y", "z"):
                raise ValueError("Well %s: completion direction must be x, y or z, got %r" % (name, d))
            c = grid.index(i - 1, j - 1, k - 1)
            if c < 0:
                raise ValueError("Well %s: completion (%d, %d, %d) is in an inactive cell (grid.active)" % (name, i, j, k))
            if c in cells:
                raise ValueError("Well %s: cell (%d, %d, %d) is completed twice" % (name, i, j, k))
            cells.append(c)
            dirs.append(d)
            lengths.append(np.nan if ln is None else float(ln))
            layers.append(k)
        e0 = w["completions"][0]
        i0, j0 = (int(e0["i"]), int(e0["j"])) if isinstance(e0, dict) else (int(e0[0]), int(e0[1]))
        return np.array(cells, np.int64), dirs, np.array(lengths), i0 - 1, j0 - 1, layers
    i, j = int(w["i"]) - 1, int(w["j"]) - 1
    if not (0 <= i < grid.nx and 0 <= j < grid.ny):
        raise ValueError("Well %s: (i, j) = (%d, %d) is outside the grid" % (name, i + 1, j + 1))
    layers = [int(k) for k in w.get("perforations", list(range(1, grid.nz + 1)))]
    for k in layers:
        if not 1 <= k <= grid.nz:
            raise ValueError("Well %s: perforated layer %d is outside 1..%d" % (name, k, grid.nz))
    cells = np.array([grid.index(i, j, k - 1) for k in layers], dtype=np.int64)
    if np.any(cells < 0):
        raise ValueError("Well %s: a perforated layer is in an inactive cell (grid.active)" % name)
    return cells, None, None, i, j, layers


def _shut_times(name, w, n, start_date):
    """completions given as {i, j, k, ..., shut: date} close from that date on (a water shut-off, a plug);
    'shut_fraction: f' closes only that share of the completion (its WI x (1 - f)), for an interval that fills part
    of a cell. Returns (time per perforation, inf = never; open share after it)."""
    t, keep = np.full(n, np.inf), np.zeros(n)
    for c, e in enumerate(w.get("completions") or []):
        if isinstance(e, dict) and e.get("shut") is not None:
            if start_date is None:
                raise ValueError("Well %s: a completion's 'shut' date needs the config's start_date" % name)
            import pandas as pd
            t[c] = (pd.Timestamp(str(e["shut"])) - pd.Timestamp(str(start_date))).days
            f = float(e.get("shut_fraction", 1.0))
            if not 0.0 < f <= 1.0:
                raise ValueError("Well %s: shut_fraction must be in (0, 1], got %g" % (name, f))
            keep[c] = 1.0 - f
    return t, keep


def build_wells(cfg_wells, grid, units, start_date=None):
    wells = []
    names = set()
    for w in cfg_wells or []:
        name = str(w["name"])
        if name in names:
            raise ValueError("Duplicate well name %s" % name)
        names.add(name)
        kind = str(w.get("type", "producer")).lower()
        if kind not in ("producer", "injector"):
            raise ValueError("Well %s: type must be producer or injector" % name)
        cells, dirs, lengths, i, j, layers = _completions(name, w, grid)
        if lengths is not None:
            lengths = units.to_internal(lengths, "length")
        rw = units.to_internal(float(w.get("rw", 0.3 if units.system == "field" else 0.1)), "length")
        skin = float(w.get("skin", 0.0))
        wi = peaceman_wi(grid, cells, rw, skin, dirs, lengths) * float(w.get("wi_multiplier", 1.0))
        st, keep = _shut_times(name, w, len(cells), start_date)
        ref = w.get("ref_depth")
        ref = grid.depth[cells].min() if ref is None else units.to_internal(float(ref), "length")
        vwgr = float(w.get("vapour_wgr", 0.0))
        if vwgr < 0:
            raise ValueError("Well %s: vapour_wgr must be >= 0" % name)
        # user units: water rate per gas rate (field: STB/Mscf; metric: Sm3/Sm3)
        vwgr = units.to_internal(vwgr, "water_rate") / units.to_internal(1.0, "gas_rate")
        wells.append(Well(name=name, kind=kind, fluid=str(w.get("fluid", "water")).lower(),
                          cells=cells, wi=wi, ref_depth=float(ref), i=i + 1, j=j + 1, layers=layers,
                          shut_t=st, shut_keep=keep, vapour_wgr=vwgr))
    return wells
