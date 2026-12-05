"""A tiny forward-mode automatic differentiation (AD) class, vectorised with numpy.

Every residual term in a finite-volume simulator depends on the unknowns of
only a few cells (a cell, its two neighbours across a face, or a well's BHP).
So instead of carrying a full sparse Jacobian around, each AD value carries
derivatives with respect to a small number of named *slots*:

    'C'  the cell the quantity lives in            (3 derivatives: p, Sw, X)
    'L'  the left cell of a face                   (3 derivatives)
    'R'  the right cell of a face                  (3 derivatives)
    'W'  the bottom-hole pressure of the well      (1 derivative)

    val : ndarray (m,)
    jac : dict  slot -> ndarray (k, m)   d(val[i]) / d(var_j of slot)  for j < k

All operations are element-wise, so they are fast and the Jacobian can be
assembled at the end by scattering each slot's derivatives into the global
sparse matrix (see simulator.py).
"""
import numpy as np


class AD:
    __slots__ = ("val", "jac")
    __array_ufunc__ = None        # make numpy defer to our reflected operators

    def __init__(self, val, jac=None):
        self.val = np.asarray(val, dtype=float)
        self.jac = {} if jac is None else jac

    # ------------------------------------------------------------------ setup
    @staticmethod
    def variables(values, slot="C"):
        """Create independent variables with identity derivatives in `slot`."""
        nv = len(values)
        out = []
        for k, v in enumerate(values):
            v = np.asarray(v, dtype=float)
            d = np.zeros((nv, v.size))
            d[k] = 1.0
            out.append(AD(v.copy(), {slot: d}))
        return out

    def __repr__(self):
        return "AD(val=%r, slots=%r)" % (self.val, list(self.jac))

    def __len__(self):
        return self.val.size

    # ------------------------------------------------------------ arithmetic
    def __add__(self, o):
        if isinstance(o, AD):
            jac = dict(self.jac)
            for s, d in o.jac.items():
                jac[s] = jac[s] + d if s in jac else d
            return AD(self.val + o.val, jac)
        return AD(self.val + o, self.jac)

    __radd__ = __add__

    def __neg__(self):
        return AD(-self.val, {s: -d for s, d in self.jac.items()})

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, AD):
            jac = {s: d * o.val for s, d in self.jac.items()}
            for s, d in o.jac.items():
                t = d * self.val
                jac[s] = jac[s] + t if s in jac else t
            return AD(self.val * o.val, jac)
        return AD(self.val * o, {s: d * o for s, d in self.jac.items()})

    __rmul__ = __mul__

    def reciprocal(self):
        inv = 1.0 / self.val
        inv2 = inv * inv
        return AD(inv, {s: -d * inv2 for s, d in self.jac.items()})

    def __truediv__(self, o):
        if isinstance(o, AD):
            return self * o.reciprocal()
        return self * (1.0 / np.asarray(o, dtype=float))

    def __rtruediv__(self, o):
        return self.reciprocal() * o

    def __pow__(self, n):
        if isinstance(n, AD):
            raise TypeError("AD ** AD is not supported")
        v = self.val
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.power(v, n)
            dv = n * np.power(v, n - 1.0)
        dv = np.where(np.isfinite(dv), dv, 0.0)
        return AD(out, {s: d * dv for s, d in self.jac.items()})


# ----------------------------------------------------------------- functions
def value(a):
    return a.val if isinstance(a, AD) else a


def exp(a):
    if isinstance(a, AD):
        e = np.exp(a.val)
        return AD(e, {s: d * e for s, d in a.jac.items()})
    return np.exp(a)


def log(a):
    if isinstance(a, AD):
        return AD(np.log(a.val), {s: d / a.val for s, d in a.jac.items()})
    return np.log(a)


def where(cond, a, b):
    """Element-wise select, derivatives follow the selected branch."""
    cond = np.asarray(cond, dtype=bool)
    va, vb = value(a), value(b)
    val = np.where(cond, va, vb)
    ja = a.jac if isinstance(a, AD) else {}
    jb = b.jac if isinstance(b, AD) else {}
    if not ja and not jb:
        return val
    jac = {}
    for s in set(ja) | set(jb):
        da = ja.get(s, 0.0)
        db = jb.get(s, 0.0)
        jac[s] = np.where(cond, da, db)
    return AD(val, jac)


def clip(a, lo, hi):
    """Clip to [lo, hi]; derivative is zero outside the interval."""
    v = value(a)
    return where(v < lo, lo, where(v > hi, hi, a))


def interp(x, xp, fp):
    """Piecewise-linear interpolation with linear extrapolation at both ends."""
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    xv = value(x)
    idx = np.clip(np.searchsorted(xp, xv) - 1, 0, len(xp) - 2)
    slope = (fp[idx + 1] - fp[idx]) / (xp[idx + 1] - xp[idx])
    val = fp[idx] + slope * (xv - xp[idx])
    if isinstance(x, AD):
        return AD(val, {s: d * slope for s, d in x.jac.items()})
    return val


def take(a, idx, slot_map=None):
    """Gather entries `idx`, optionally renaming derivative slots
    (e.g. cell quantity -> left side of a face: {'C': 'L'})."""
    if not isinstance(a, AD):
        return np.asarray(a)[idx]
    slot_map = slot_map or {}
    return AD(a.val[idx], {slot_map.get(s, s): d[:, idx] for s, d in a.jac.items()})


def jac_block(a, slot, k, m):
    """Dense (k, m) derivative block of `a` w.r.t. `slot` (zeros if absent)."""
    if isinstance(a, AD) and slot in a.jac:
        d = a.jac[slot]
        if d.shape == (k, m):
            return d
        return np.broadcast_to(d, (k, m))
    return np.zeros((k, m))
