"""Well-log properties into a grid: upscale log samples to the cells that hold them, then krige.

Kriging is done in stratigraphic space: (x, y) of the cell centre and the layer index k, so layers
correlate across faults. The variogram model is
    nugget + a stratigraphic structure (lateral range rA, vertical range in layers)
            + a zonal structure that depends only on lateral distance (range rB),
the zonal part being the variance between wells' average values: within one well the vertical
variogram levels off below the total variance, so part of it only shows from well to well.
A property is estimated as a vertical trend (layer means of the well cells, smoothed) plus a
simple-kriged residual.

    cells, sample_cell = upscale(g, mask, samples)                 # samples: dict of e, n, z, values...
    model, ev = fit_variogram(cells, residual)
    est, sd = simple_krige(model, (x, y, k), residual, targets)

Settings a case may change are in KrigingOptions.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class KrigingOptions:
    lateral_bins: np.ndarray = field(default_factory=lambda: np.array(
        [0, 100, 200, 300, 450, 600, 800, 1000, 1300, 1700, 2200, 3000], float))   # m
    vertical_bins: np.ndarray = field(default_factory=lambda: np.arange(0.5, 25, 1.0))  # layers
    same_well_radius: float = 60.0      # m; cell pairs this close in map view count as "along one well"
    min_pairs: int = 10                 # lag bins with fewer pairs are not used
    plateau_layers: tuple = (6, 20)     # vertical lags (layers) averaged for the stratigraphic plateau
    vertical_ranges: np.ndarray = field(default_factory=lambda: np.arange(1, 31, 0.5))   # layers searched
    lateral_ranges: np.ndarray = field(default_factory=lambda: np.arange(50, 3001, 25.0))  # m searched
    trend_smooth: int = 2               # layers either side in the vertical-trend running mean
    chunk: int = 4000                   # target cells per kriging block (memory)
    max_lateral: float = 40.0           # m; a sample farther than this from its cell's centre is dropped
    bucket: float = 100.0               # m; map squares for the sample-to-cell search


def expo(h, rng):
    return 1 - np.exp(-3 * h / rng)


# ----------------------------------------------------------------------------- upscaling
def cell_geometry(g):
    """Cell centre x, y and top / base depth (means of the 4 corners), each (nz, ny, nx)."""
    X, Y, Z = g.corners(world=True)
    return (X.mean(axis=(1, 3, 5)), Y.mean(axis=(1, 3, 5)),
            Z[:, 0].mean(axis=(2, 4)), Z[:, 1].mean(axis=(2, 4)))


def upscale(g, mask, s, opts: KrigingOptions | None = None, means=("phi", "vsh", "net"),
            perm="k", net="net"):
    """Average log samples into the cells of g (where mask) that contain them.

    s: dict of arrays e, n, z (positions; z = depth) and per-sample values, plus "well".
    Per cell: arithmetic means of the fields in `means`; for `perm` (if present) the arithmetic mean
    (flow along the layers, stored as log10 in "logk") and harmonic / arithmetic ratio ("lkvkh",
    log10, flow across the beds); with `net` (a 0/1 field), net means of phi and perm too.
    Returns (cells, sample_cell): cells is a dict of per-cell arrays k, j, i, x, y, n, well, flat and
    the averages; sample_cell is the flat cell index of every sample (-1 outside)."""
    opts = opts or KrigingOptions()
    cx, cy, ztop, zbot = cell_geometry(g)
    kk, jj, ii = np.nonzero(mask)
    px, py, pt, pb = cx[mask], cy[mask], ztop[mask], zbot[mask]
    B = opts.bucket
    bx, by = np.floor(px / B).astype(int), np.floor(py / B).astype(int)
    buckets = defaultdict(list)
    for idx, key in enumerate(zip(bx, by)):
        buckets[key].append(idx)
    buckets = {k: np.array(v) for k, v in buckets.items()}
    cell = np.full(len(s["z"]), -1)
    for t, (e, n, z) in enumerate(zip(s["e"], s["n"], s["z"])):
        ex, ny_ = int(np.floor(e / B)), int(np.floor(n / B))
        cand = [buckets[(ex + a, ny_ + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (ex + a, ny_ + b) in buckets]
        if not cand:
            continue
        c = np.concatenate(cand)
        c = c[(pt[c] <= z) & (z < pb[c])]
        if c.size == 0:
            continue
        d = np.hypot(px[c] - e, py[c] - n)
        if d.min() <= opts.max_lateral:
            cell[t] = c[np.argmin(d)]
    ok = cell >= 0
    uc, inv = np.unique(cell[ok], return_inverse=True)
    cnt = np.bincount(inv)
    out = dict(k=kk[uc], j=jj[uc], i=ii[uc], x=px[uc], y=py[uc], n=cnt)
    for f in means:
        if f in s:
            out[f] = np.bincount(inv, s[f][ok]) / cnt
    if perm in s:
        k = s[perm][ok]
        karith = np.bincount(inv, k) / cnt
        kharm = cnt / np.bincount(inv, 1 / k)
        out["logk"] = np.log10(karith)
        out["lkvkh"] = np.log10(np.clip(kharm / karith, 1e-3, 1))
        if net in s:
            w = s[net][ok]
            nn = np.bincount(inv, w, len(uc))
            with np.errstate(invalid="ignore", divide="ignore"):
                out["phi_net"] = np.bincount(inv, s["phi"][ok] * w, len(uc)) / nn
                out["logk_net"] = np.log10(np.bincount(inv, k * w, len(uc)) / nn)
            out["ntg"] = nn / cnt
    wells = s["well"][ok]
    first = np.zeros(len(uc), int)
    first[inv[::-1]] = np.arange(ok.sum())[::-1]
    out["well"] = wells[first]
    shape = mask.shape
    out["flat"] = np.ravel_multi_index((out["k"], out["j"], out["i"]), shape)
    return out, np.where(ok, np.flatnonzero(mask.ravel())[np.clip(cell, 0, None)], -1)


# ----------------------------------------------------------------------------- variograms
def experimental(cells, v, opts: KrigingOptions | None = None):
    """Lateral (same layer, cell pairs at any wells) and vertical (same well, within same_well_radius in
    map view) semivariograms: ((lag, gamma, pairs), (lag, gamma, pairs))."""
    opts = opts or KrigingOptions()
    x, y, k, w = cells["x"], cells["y"], cells["k"], cells["well"]
    dx = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    dk = np.abs(k[:, None] - k[None])
    g2 = 0.5 * (v[:, None] - v[None]) ** 2
    up = np.triu(np.ones_like(dk, bool), 1)
    out = []
    for sel, d, bins in ((up & (dk == 0), dx, opts.lateral_bins),
                         (up & (w[:, None] == w[None]) & (dx < opts.same_well_radius), dk.astype(float),
                          opts.vertical_bins)):
        h, gam, npair = [], [], []
        for a, b in zip(bins[:-1], bins[1:]):
            s = sel & (d >= a) & (d < b)
            if s.sum() >= opts.min_pairs:
                h.append(d[s].mean())
                gam.append(g2[s].mean())
                npair.append(int(s.sum()))
        out.append((np.array(h), np.array(gam), np.array(npair)))
    return out


def model_gamma(m, h=0.0, k=0.0):
    """Semivariogram of model m at lateral lag h (m) and vertical lag k (layers)."""
    c = m["nugget"] * ((np.asarray(h) > 0) | (np.asarray(k) > 0))
    for s, hr, vr in m["structs"]:
        c = c + s * expo(np.sqrt((h / hr) ** 2 + (k / vr) ** 2), 1.0)
    return c


def fit_variogram(cells, v, opts: KrigingOptions | None = None):
    """Fit the nested model (module docstring) to the experimental variograms of v.
    Returns (model, experimental)."""
    opts = opts or KrigingOptions()
    (hh, gh, nh), (hv, gv, nv) = experimental(cells, v, opts)
    var = float(v.var())
    nug = float(np.clip(2 * gv[0] - gv[1], 0, gv[0])) if len(gv) > 1 else 0.0
    lo, hi = opts.plateau_layers
    sel = (hv >= lo) & (hv <= hi)
    plateau = float(np.clip(np.mean(gv[sel]) if sel.any() else var, nug, var))
    a, b = plateau - nug, var - plateau            # both >= 0, so the covariance stays valid
    vgrid = opts.vertical_ranges
    vr = float(vgrid[np.argmin([np.sum(nv * (gv - nug - a * expo(hv, r)) ** 2) for r in vgrid])])
    hgrid = opts.lateral_ranges
    best = (np.inf, hgrid[0], hgrid[0])
    for ra in hgrid:
        for rb in hgrid[hgrid >= ra]:
            e = np.sum(nh * (gh - nug - a * expo(hh, ra) - b * expo(hh, rb)) ** 2)
            if e < best[0]:
                best = (e, ra, rb)
    m = dict(nugget=nug, structs=[(a, float(best[1]), vr), (b, float(best[2]), np.inf)], var=var)
    return m, ((hh, gh, nh), (hv, gv, nv))


# ----------------------------------------------------------------------------- kriging
def cov(m, ax, ay, ak, bx, by, bk):
    """Covariance of model m between point sets a (t) and b (n): (t, n), nugget excluded."""
    dh = np.hypot(ax[:, None] - bx[None], ay[:, None] - by[None])
    dk = ak[:, None].astype(float) - bk[None]
    c = np.zeros_like(dh)
    for s, hr, vr in m["structs"]:
        c += s * np.exp(-3 * np.sqrt((dh / hr) ** 2 + (dk / vr) ** 2))
    return c


def simple_krige(m, data, resid, targ, want_sd=True, opts: KrigingOptions | None = None):
    """Global simple kriging (zero mean) of resid from data (x, y, k) at targ (x, y, k).

    The nugget sits on the data diagonal only, so the estimate is smooth through the wells (the
    upscaled value is a noisy measure of the cell's value). Returns estimate and kriging SD."""
    opts = opts or KrigingOptions()
    C = cov(m, *data, *data) + np.eye(len(data[0])) * (m["nugget"] + 1e-6 * m["var"])
    L = np.linalg.cholesky(C)
    w_dual = np.linalg.solve(L.T, np.linalg.solve(L, resid))
    sill = sum(s for s, _, _ in m["structs"])
    est, sd = np.empty(len(targ[0])), np.empty(len(targ[0]))
    for a in range(0, len(targ[0]), opts.chunk):
        sl = slice(a, a + opts.chunk)
        c = cov(m, *(t[sl] for t in targ), *data)
        est[sl] = c @ w_dual
        if want_sd:
            v = np.linalg.solve(L, c.T)
            sd[sl] = np.sqrt(np.clip(sill - (v * v).sum(axis=0), 0, None))
    return est, sd


def vertical_trend(k, v, nz, opts: KrigingOptions | None = None):
    """Layer means of v from the well cells, filled between layers and smoothed with a running mean."""
    opts = opts or KrigingOptions()
    n = opts.trend_smooth
    s, c = np.bincount(k, v, nz), np.bincount(k, minlength=nz)
    lay = np.arange(nz)
    have = c > 0
    mean = np.interp(lay, lay[have], s[have] / c[have])
    w = np.ones(2 * n + 1)
    num = np.convolve(np.pad(mean * np.maximum(c, 1), n, mode="edge"), w, "valid")
    den = np.convolve(np.pad(np.maximum(c, 1).astype(float), n, mode="edge"), w, "valid")
    return num / den
