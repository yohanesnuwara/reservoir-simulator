"""Map-view polygons (fault gaps, outlines): reading, point-in-polygon and segment crossing.

    polys = read_polygons("faults.dat", start_token="FAULT")   # list of (n, 2) arrays
    inside = in_polygons(polys, x, y)                          # bool, same shape as x
    hit = segments_cross(polys, x0, y0, x1, y1)                # index of the first polygon each
                                                               # segment passes through, or -1
"""
from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath


def read_polygons(path, start_token: str = "FAULT", comment: str = "!", min_points: int = 3):
    """Polygons from an ASCII file where each polygon starts at a header line containing start_token
    and continues with "x y [z]" rows (z is ignored). Lines starting with comment are skipped."""
    polys, cur = [], None
    with open(path, errors="replace") as fh:
        for ln in fh:
            if ln.startswith(comment):
                continue
            tok = ln.split()
            if start_token in tok:
                if cur:
                    polys.append(np.array(cur))
                cur = []
                continue
            if cur is not None and len(tok) in (2, 3):
                try:
                    cur.append([float(tok[0]), float(tok[1])])
                except ValueError:
                    pass
    if cur:
        polys.append(np.array(cur))
    return [p for p in polys if len(p) >= min_points]


def in_polygons(polys, x, y, return_index: bool = False):
    """True where (x, y) lies inside any polygon; with return_index, the index of the polygon
    (the last one, where polygons overlap) or -1."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    pts = np.c_[x.ravel(), y.ravel()]
    idx = np.full(len(pts), -1)
    for n, p in enumerate(polys):
        lo, hi = p.min(axis=0), p.max(axis=0)
        box = np.all((pts >= lo) & (pts <= hi), axis=1)
        if box.any():
            inside = MplPath(p, closed=True).contains_points(pts[box])
            sel = np.flatnonzero(box)[inside]
            idx[sel] = n
    idx = idx.reshape(x.shape)
    return idx if return_index else idx >= 0


def segments_cross(polys, x0, y0, x1, y1, step: float = 5.0):
    """For segments (x0, y0)-(x1, y1), the index of a polygon the segment passes through, or -1.
    Tested at points every `step` m along the segment (end points included), so polygons narrower
    than step can be missed."""
    x0, y0, x1, y1 = (np.asarray(a, float).ravel() for a in (x0, y0, x1, y1))
    n = int(np.ceil(np.max(np.hypot(x1 - x0, y1 - y0)) / step)) + 1 if len(x0) else 1
    t = np.linspace(0, 1, max(n, 2))
    xs = x0[:, None] + t[None] * (x1 - x0)[:, None]
    ys = y0[:, None] + t[None] * (y1 - y0)[:, None]
    idx = in_polygons(polys, xs, ys, return_index=True)
    hit = np.where((idx >= 0).any(axis=1), idx.max(axis=1), -1)
    return hit


def strike_deg(polys) -> float:
    """Length-weighted mean strike (degrees clockwise from north, 0-180) of elongated polygons, from
    each polygon's principal axis. Directions are averaged as doubled angles, so 5 and 175 give 0."""
    s = c = 0.0
    for p in polys:
        q = p - p.mean(axis=0)
        w, v = np.linalg.eigh(np.cov(q.T))
        ax = v[:, np.argmax(w)]
        length = 4 * np.sqrt(w.max())
        theta = np.arctan2(ax[0], ax[1])                 # from north, clockwise (x = east)
        s += length * np.sin(2 * theta)
        c += length * np.cos(2 * theta)
    return float(np.degrees(0.5 * np.arctan2(s, c)) % 180)


def push_outside(polys, x, y, push: float = 1.0):
    """Points inside a polygon moved to the nearest point of its outline, then `push` m beyond it;
    points outside every polygon are unchanged. Inside a fault gap this picks the side a point belongs
    to (the nearer cut-off line), as LatticeSurface.fill_gaps does for depths."""
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    idx = in_polygons(polys, x, y, return_index=True)
    for n in np.unique(idx[idx >= 0]):
        sel = idx == n
        p = polys[n]
        a, b = p, np.roll(p, -1, axis=0)                     # edges a -> b
        px, py = x[sel][:, None], y[sel][:, None]
        ab = b - a
        t = np.clip(((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
        qx, qy = a[:, 0] + t * ab[:, 0], a[:, 1] + t * ab[:, 1]
        d = np.hypot(qx - px, qy - py)
        k = np.argmin(d, axis=1)
        r = np.arange(len(k))
        nx_, ny_ = qx[r, k], qy[r, k]
        dx, dy = nx_ - px[:, 0], ny_ - py[:, 0]
        L = np.maximum(np.hypot(dx, dy), 1e-9)
        x[sel], y[sel] = nx_ + push * dx / L, ny_ + push * dy / L
    return x, y
