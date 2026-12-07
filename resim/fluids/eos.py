"""Two-parameter cubic equation of state (Peng-Robinson 1978 by default, or Soave-Redlich-Kwong) with Peneloux
volume shift, and Lohrenz-Bray-Clark viscosity. The forms' constants are in data/eos_forms.csv.

Units: pressure bar, temperature K, molar volume m3/kmol, molar mass kg/kmol, viscosity cP.

    fl = Fluid(names, mw, tc, pc, omega, vc, shift, kij, form="pr78")
    fl.flash(z, p, t)        -> Flash: phase split, compositions, molar volumes, densities
    fl.stable(z, p, t)       -> True if z is one phase at (p, t) (Michelsen tangent-plane test)
    fl.bubble_point(z, t)    -> bubble-point pressure
    fl.viscosity(x, p, t)    -> LBC viscosity of a phase of composition x

The volume shift c_i (m3/kmol) changes volumes, not phase equilibrium (it adds -c_i p / RT to ln phi_i in
every phase); it is kept in ln phi so that gravity grading (fugacities at different pressures) stays right.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

R = 0.0831446261815324          # bar m3 / (kmol K)
SQ2 = np.sqrt(2.0)
T_STD, P_STD = 288.15, 1.01325  # 15 degC, 1 atm
V_STD = R * T_STD / P_STD       # ideal-gas standard volume, m3 per kmol (23.645)
LBC_A = (0.1023, 0.023364, 0.058533, -0.040758, 0.0093324)


def _read_forms():
    with open(Path(__file__).resolve().parent / "data" / "eos_forms.csv") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    return {r[0]: {k: float(v) for k, v in zip(rows[0][1:], r[1:])} for r in rows[1:]}


FORMS = _read_forms()


def _m(omega, f):
    w = np.asarray(omega, float)
    lo = f["m0_lo"] + f["m1_lo"] * w + f["m2_lo"] * w ** 2 + f["m3_lo"] * w ** 3
    hi = f["m0_hi"] + f["m1_hi"] * w + f["m2_hi"] * w ** 2 + f["m3_hi"] * w ** 3
    return np.where(w <= f["omega_cut"], lo, hi)


@dataclass
class Flash:
    """Result of a two-phase flash of feed z at (p, t). beta = vapour mole fraction (0: all liquid, 1: all vapour)."""
    p: float
    t: float
    beta: float
    x: np.ndarray            # liquid composition
    y: np.ndarray            # vapour composition
    v_liq: float = np.nan    # shifted molar volumes, m3/kmol
    v_vap: float = np.nan
    rho_liq: float = np.nan  # kg/m3
    rho_vap: float = np.nan
    z_vap: float = np.nan    # vapour compressibility factor (unshifted)
    phases: int = 2


@dataclass
class Fluid:
    names: list
    mw: np.ndarray
    tc: np.ndarray
    pc: np.ndarray
    omega: np.ndarray
    vc: np.ndarray
    shift: np.ndarray                       # c_i at 15 degC, m3/kmol
    kij: np.ndarray
    sg: np.ndarray = field(default=None)    # specific gravity of characterised fractions (NaN for defined ones)
    shift_dt: np.ndarray = field(default=None)   # d c_i / dT, m3/(kmol K): temperature-dependent shift (0 = constant)
    form: str = "pr78"                           # a row of data/eos_forms.csv

    def __post_init__(self):
        for f in ("mw", "tc", "pc", "omega", "vc", "shift"):
            setattr(self, f, np.asarray(getattr(self, f), float))
        self.kij = np.asarray(self.kij, float)
        if self.sg is None:
            self.sg = np.full(len(self.mw), np.nan)
        self.shift_dt = np.zeros(len(self.mw)) if self.shift_dt is None else np.asarray(self.shift_dt, float)
        f = FORMS[self.form]
        self._f = f
        self._u, self._w = f["u"], f["w"]
        self._d = np.sqrt(self._u ** 2 - 4 * self._w)
        self._cache_t = None

    @property
    def n(self):
        return len(self.mw)

    def b(self):
        """Co-volumes b_i, m3/kmol."""
        return self._f["omega_b"] * R * self.tc / self.pc

    def c(self, t):
        """Volume shifts at temperature t (K): c_i + dc_i/dT (t - 288.15)."""
        return self.shift + self.shift_dt * (t - 288.15)

    def copy(self, **changes):
        out = replace(self, **{k: (v if k == "form" else np.array(v, float)) for k, v in changes.items()})
        out._cache_t = None
        return out

    # ------------------------------------------------------------------ mixing and roots
    def _ab(self, t):
        if self._cache_t != t:
            ac = self._f["omega_a"] * R ** 2 * self.tc ** 2 / self.pc
            alpha = (1 + _m(self.omega, self._f) * (1 - np.sqrt(t / self.tc))) ** 2
            a = ac * alpha
            self._aij = np.sqrt(np.outer(a, a)) * (1 - self.kij)
            self._b = self.b()
            self._cache_t = t
        return self._aij, self._b

    def _mix(self, x, p, t):
        aij, b = self._ab(t)
        sa = aij @ x
        am, bm = float(x @ sa), float(x @ b)
        return sa, am, bm, am * p / (R * t) ** 2, bm * p / (R * t)

    def _roots(self, A, B):
        u, w = self._u, self._w
        r = np.roots([1.0, -(1 + B - u * B), A + w * B ** 2 - u * B - u * B ** 2, -(A * B + w * B ** 2 + w * B ** 3)])
        r = np.real(r[np.abs(np.imag(r)) < 1e-9])
        return r[r > B]

    def _z(self, A, B, phase):
        r = self._roots(A, B)
        if phase == "liq":
            return float(r.min())
        if phase == "vap":
            return float(r.max())
        if len(r) == 1:
            return float(r[0])
        # lowest Gibbs energy root
        def g(z):
            return z - 1 - np.log(z - B) - A / (self._d * B) * self._log_term(z, B)
        return float(min((r.min(), r.max()), key=g))

    def _log_term(self, z, B):
        u, d = self._u, self._d
        return np.log((2 * z + B * (u + d)) / (2 * z + B * (u - d)))

    def ln_phi(self, x, p, t, phase="auto"):
        """ln fugacity coefficients (with the volume-shift term) and Z of phase x."""
        x = np.asarray(x, float) / np.sum(x)
        sa, am, bm, A, B = self._mix(x, p, t)
        z = self._z(A, B, phase)
        _, b = self._ab(t)
        lp = (b / bm * (z - 1) - np.log(z - B)
              - A / (self._d * B) * (2 * sa / am - b / bm) * self._log_term(z, B))
        return lp - self.c(t) * p / (R * t), z

    def molar_volume(self, x, p, t, phase="auto"):
        x = np.asarray(x, float) / np.sum(x)
        _, _, _, A, B = self._mix(x, p, t)
        z = self._z(A, B, phase)
        return z * R * t / p - float(x @ self.c(t)), z

    def density(self, x, p, t, phase="auto"):
        x = np.asarray(x, float) / np.sum(x)
        v, _ = self.molar_volume(x, p, t, phase)
        return float(x @ self.mw) / v

    # ------------------------------------------------------------------ equilibrium
    def wilson_k(self, p, t):
        return self.pc / p * np.exp(5.373 * (1 + self.omega) * (1 - self.tc / t))

    def stability(self, z, p, t, tol=1e-10, maxit=300):
        """Michelsen tangent-plane test. Returns (stable, best trial composition, ln K estimate). The K estimate is
        oriented as y / x and built from the unnormalised trial (sum > 1), so a flash started from it has the feed
        strictly inside the two-phase region (a normalised trial would put Rachford-Rice exactly at its edge)."""
        z = np.asarray(z, float) / np.sum(z)
        lpz, _ = self.ln_phi(z, p, t)
        d = np.log(np.maximum(z, 1e-300)) + lpz
        k = self.wilson_k(p, t)
        best = (True, None, None)
        top = 0.0
        for vapour_like, trial in ((True, z * k), (False, z / k)):
            w = trial.copy()
            for _ in range(maxit):
                lpw, _ = self.ln_phi(w / w.sum(), p, t)
                lw = d - lpw
                wn = np.exp(lw)
                if np.max(np.abs(np.log(np.maximum(wn, 1e-300)) - np.log(np.maximum(w, 1e-300)))) < tol:
                    w = wn
                    break
                w = wn
            s = w.sum()
            trivial = np.max(np.abs(w / s - z)) < 1e-5
            if not trivial and s > 1 + 1e-8 and s > top:
                top = s
                yk = w / s
                lnk = np.log(np.maximum(w, 1e-300) / np.maximum(z, 1e-300))
                best = (False, yk, lnk if vapour_like else -lnk)
        return best

    def stable(self, z, p, t):
        return self.stability(z, p, t)[0]

    @staticmethod
    def rachford_rice(z, k):
        """Vapour fraction from sum z (K - 1) / (1 + V (K - 1)) = 0, clipped to [0, 1] (a feed outside the
        two-phase region for these K returns 0 or 1)."""
        k = np.maximum(k, 1e-12)
        f = lambda v: np.sum(z * (k - 1) / (1 + v * (k - 1)))  # noqa: E731
        if f(0.0) <= 0:
            return 0.0
        if f(1.0) >= 0:
            return 1.0
        return brentq(f, 0.0, 1.0, xtol=1e-15)

    def flash(self, z, p, t, tol=1e-11, maxit=500):
        """Isothermal two-phase flash. A stable feed returns one phase (beta 0 for liquid-like, 1 for vapour)."""
        z = np.asarray(z, float) / np.sum(z)
        stab, yk, lnk = self.stability(z, p, t)
        if stab:
            tpc = float(np.sum(z * self.vc * self.tc) / np.sum(z * self.vc))     # Li's pseudo-critical T
            f = Flash(p, t, 0.0 if t < tpc else 1.0, z.copy(), z.copy(), phases=1)
            return self._finish(f, z)
        k = np.exp(lnk)
        k = np.where(np.isfinite(k) & (k > 0), k, self.wilson_k(p, t))
        for _ in range(maxit):
            beta = self.rachford_rice(z, k)
            x = z / (1 + beta * (k - 1))
            y = k * x
            x, y = x / x.sum(), y / y.sum()
            lpl, _ = self.ln_phi(x, p, t, "liq")
            lpv, _ = self.ln_phi(y, p, t, "vap")
            kn = np.exp(lpl - lpv)
            err = np.max(np.abs(np.log(kn) - np.log(k)))
            k = kn
            if err < tol:
                break
        beta = self.rachford_rice(z, k)
        x = z / (1 + beta * (k - 1))
        y = k * x
        x, y = x / x.sum(), y / y.sum()
        if beta <= 0.0 or beta >= 1.0 or np.max(np.abs(x - y)) < 1e-6:     # collapsed: one phase after all
            tpc = float(np.sum(z * self.vc * self.tc) / np.sum(z * self.vc))
            return self._finish(Flash(p, t, 0.0 if t < tpc else 1.0, z.copy(), z.copy(), phases=1), z)
        if self.density(x, p, t, "liq") < self.density(y, p, t, "vap"):     # keep the denser phase as liquid
            x, y, beta = y, x, 1.0 - beta
        return self._finish(Flash(p, t, float(beta), x, y), z)

    def _finish(self, f, z):
        if f.phases == 1:
            v, zz = self.molar_volume(f.x, f.p, f.t)
            rho = float(f.x @ self.mw) / v
            if f.beta == 0.0:
                f.v_liq, f.rho_liq = v, rho
            else:
                f.v_vap, f.rho_vap, f.z_vap = v, rho, zz
            return f
        f.v_liq, _ = self.molar_volume(f.x, f.p, f.t, "liq")
        f.v_vap, f.z_vap = self.molar_volume(f.y, f.p, f.t, "vap")
        f.rho_liq = float(f.x @ self.mw) / f.v_liq
        f.rho_vap = float(f.y @ self.mw) / f.v_vap
        return f

    def bubble_point(self, z, t, p_hi=600.0, p_lo=1.0, tol=0.01):
        """Saturation pressure of a liquid feed: the highest pressure at which it splits, by bisection on the
        stability test (robust for black oils; for near-critical fluids use a smaller tol)."""
        z = np.asarray(z, float) / np.sum(z)
        hi, lo = p_hi, None
        if not self.stable(z, hi, t):
            raise ValueError(f"feed is two-phase at {p_hi} bar")
        for p in np.geomspace(p_hi, p_lo, 40)[1:]:
            if not self.stable(z, p, t):
                lo = p
                break
            hi = p
        if lo is None:
            raise ValueError("no saturation pressure above p_lo")
        while hi - lo > tol:
            mid = 0.5 * (hi + lo)
            if self.stable(z, mid, t):
                hi = mid
            else:
                lo = mid
        return 0.5 * (hi + lo)

    # ------------------------------------------------------------------ viscosity
    def viscosity(self, x, p, t, phase="auto", vc_mult=None):
        """Lohrenz, Bray & Clark (1964) viscosity, cP; vc_mult scales component Vc (the usual LBC tuning knob)."""
        x = np.asarray(x, float) / np.sum(x)
        vc = self.vc if vc_mult is None else self.vc * vc_mult
        pc_atm = self.pc / 1.01325
        tr = t / self.tc
        xi = self.tc ** (1 / 6) / (np.sqrt(self.mw) * pc_atm ** (2 / 3))
        with np.errstate(invalid="ignore"):
            mu_i = np.where(tr <= 1.5, 34e-5 * tr ** 0.94, 17.78e-5 * (4.58 * tr - 1.67) ** 0.625) / xi
        sm = np.sqrt(self.mw)
        mu0 = float(np.sum(x * mu_i * sm) / np.sum(x * sm))
        tpc, ppc, mwm = float(x @ self.tc), float(x @ pc_atm), float(x @ self.mw)
        xim = tpc ** (1 / 6) / (np.sqrt(mwm) * ppc ** (2 / 3))
        v, _ = self.molar_volume(x, p, t, phase)
        rr = float(x @ vc) / v
        poly = sum(a * rr ** k for k, a in enumerate(LBC_A))
        return mu0 + (poly ** 4 - 1e-4) / xim
