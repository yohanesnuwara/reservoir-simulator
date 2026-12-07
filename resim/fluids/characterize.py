"""Build an EOS fluid from a laboratory composition: defined components from a table, C6+ fractions from their
molar mass and specific gravity, a plus fraction split by a gamma distribution, and lumping into pseudo-components.

Correlations (choices a case can swap by passing its own functions):
    Soreide (1989)            boiling point Tb from M and SG; SG of split carbon numbers, SG = 0.2855 + Cf (M - 66)^0.13
    Katz & Firoozabadi (1978) Tb of carbon numbers below Soreide's range (data/scn_boiling_points.csv: C6)
    Kesler & Lee (1976)       Tc, Pc, acentric factor from Tb and SG
    Hall & Yarborough (1971)  critical volume from M and SG
    Whitson (1983)            gamma distribution of a plus fraction's molar mass
Volume shifts of characterised fractions are set so that the EOS gives each fraction's own density at 15 degC
and 1 atm (its measured SG); defined components use the tabulated s = c / b.

    comp = [("N2", 0.461, 28.01, None), ..., ("C20+", 9.806, 505.9, 0.957)]   # name, mol %, M, SG
    scn = expand(comp, plus_split=dict(alpha=1.0))         # one row per carbon number, plus fraction split
    fl = fluid(lump(scn, groups))                          # Fluid with lumped pseudo-components
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc

from .eos import FORMS, Fluid, R, T_STD, P_STD

DATA = Path(__file__).resolve().parent / "data"


def read_table(name):
    with open(DATA / name) as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    hdr = rows[0]
    return [dict(zip(hdr, r)) for r in rows[1:]]


PURE = {r["name"]: {k: (float(v) if k != "name" else v) for k, v in r.items()} for r in read_table("pure_components.csv")}


# ----------------------------------------------------------------------------- correlations
SCN_TB = {int(r["scn"]): float(r["tb_K"]) for r in read_table("scn_boiling_points.csv")}


def soreide_tb(m, sg):
    """Normal boiling point, K (Soreide 1989)."""
    tb_r = 1928.3 - 1.695e5 * m ** -0.03522 * sg ** 3.266 * np.exp(-4.922e-3 * m - 4.7685 * sg + 3.462e-3 * m * sg)
    return tb_r / 1.8


def kesler_lee(tb, sg):
    """Tc (K), Pc (bar), acentric factor from Tb (K) and SG (Kesler & Lee 1976)."""
    tb_r = tb * 1.8
    tc_r = 341.7 + 811 * sg + (0.4244 + 0.1174 * sg) * tb_r + (0.4669 - 3.2623 * sg) * 1e5 / tb_r
    ln_pc = (8.3634 - 0.0566 / sg - (0.24244 + 2.2898 / sg + 0.11857 / sg ** 2) * 1e-3 * tb_r
             + (1.4685 + 3.648 / sg + 0.47227 / sg ** 2) * 1e-7 * tb_r ** 2
             - (0.42019 + 1.6977 / sg ** 2) * 1e-10 * tb_r ** 3)
    pc_psia = np.exp(ln_pc)
    tbr = tb_r / tc_r
    kw = tb_r ** (1 / 3) / sg
    w_lo = ((-np.log(pc_psia / 14.696) - 5.92714 + 6.09648 / tbr + 1.28862 * np.log(tbr) - 0.169347 * tbr ** 6)
            / (15.2518 - 15.6875 / tbr - 13.4721 * np.log(tbr) + 0.43577 * tbr ** 6))
    w_hi = -7.904 + 0.1352 * kw - 0.007465 * kw ** 2 + 8.359 * tbr + (1.408 - 0.01063 * kw) / tbr
    return tc_r / 1.8, pc_psia * 0.0689476, np.where(tbr < 0.8, w_lo, w_hi)


def hall_yarborough_vc(m, sg):
    """Critical volume, m3/kmol (Hall & Yarborough 1971: Vc = 0.025 M^1.15 SG^-0.7935 ft3/lbmol)."""
    return 0.025 * m ** 1.15 * sg ** -0.7935 * 0.0624280


def soreide_sg(m, cf):
    return 0.2855 + cf * (np.asarray(m, float) - 66.0) ** 0.13


# ----------------------------------------------------------------------------- plus-fraction split
def scn_mw(n):
    """Molar mass of single carbon number n (close to Katz & Firoozabadi's generalised values)."""
    return 14.0 * np.asarray(n, float) - 6.0


def gamma_split(z_plus, m_plus, n_first, n_last=80, alpha=1.0):
    """Split a plus fraction (mole fraction z_plus, molar mass m_plus) starting at carbon number n_first into
    carbon numbers n_first..n_last (the last takes the tail), with a gamma distribution of molar mass whose
    lower bound is the lower boundary of n_first. Returns (n, z, M) with sum(z) = z_plus, sum(z M) = z_plus m_plus."""
    n = np.arange(n_first, n_last + 1)
    eta = scn_mw(n_first) - 7.0
    beta = (m_plus - eta) / alpha
    bounds = np.r_[scn_mw(n) - 7.0, np.inf]
    u = (bounds - eta) / beta
    p0 = gammainc(alpha, u)
    p1 = gammainc(alpha + 1, u)
    dp0, dp1 = np.diff(p0), np.diff(p1)
    keep = dp0 > 1e-14
    z = z_plus * dp0[keep]
    m = eta + alpha * beta * dp1[keep] / dp0[keep]
    return n[keep], z, m


# ----------------------------------------------------------------------------- composition -> rows
def expand(comp, plus_split=None):
    """comp: rows (name, mole %, M, SG or None). Defined names (pure_components.csv) stay; C6..Cn fractions keep
    their M and SG (SG from the Soreide line when missing); the last row, if a plus fraction ("C20+"), is split.
    Returns a list of dicts name, z, mw, sg, kind ('defined' / 'scn')."""
    plus_split = dict(plus_split or {})
    rows = []
    for name, zz, m, sg in comp:
        rows.append(dict(name=name, z=float(zz) / 100.0, mw=float(m), sg=None if sg is None else float(sg)))
    total = sum(r["z"] for r in rows)
    for r in rows:
        r["z"] /= total
    out = [dict(r, kind="defined") for r in rows if r["name"] in PURE]
    frac = [r for r in rows if r["name"] not in PURE]
    plus = frac[-1] if frac and frac[-1]["name"].endswith("+") else None
    scns = frac[:-1] if plus else frac
    # Soreide Cf for the plus fraction: its split carbon numbers average to the measured plus SG
    if plus:
        n0 = int(plus["name"][1:-1])
        n, z, m = gamma_split(plus["z"], plus["mw"], n0, **plus_split)
        if plus["sg"] is None:
            raise ValueError("the plus fraction needs its specific gravity")
        f = lambda cf: np.sum(z * m) / np.sum(z * m / soreide_sg(m, cf)) - plus["sg"]  # noqa: E731
        cf = brentq(f, 0.05, 0.6)
        split = [dict(name=f"C{k}", z=a, mw=b, sg=float(soreide_sg(b, cf)), kind="scn") for k, a, b in zip(n, z, m)]
    else:
        cf, split = 0.27, []
    for r in scns:
        sg = r["sg"] if r["sg"] is not None else float(soreide_sg(r["mw"], cf))
        out.append(dict(name=r["name"], z=r["z"], mw=r["mw"], sg=sg, kind="scn"))
    return out + split


def carbon_number(name):
    s = name.rstrip("+")
    return int(s[1:]) if s.startswith("C") and s[1:].isdigit() else None


def lump(rows, groups):
    """Lump characterised rows into pseudo-components. groups: list of (name, first carbon number, last or None).
    Defined components pass through. Tc, Pc, omega, Vc are mole-fraction averages of the members' correlation
    values (Kay); M is the mole average and SG the volume average. Returns rows with tc, pc, omega, vc set."""
    out = []
    for r in rows:
        if r["kind"] == "defined":
            p = PURE[r["name"]]
            out.append(dict(r, tc=p["tc"], pc=p["pc"], omega=p["omega"], vc=p["vc"], s=p["s"], sg=np.nan))
    scn = [r for r in rows if r["kind"] == "scn"]
    for r in scn:
        cn = carbon_number(r["name"])
        tb = SCN_TB[cn] if cn in SCN_TB else soreide_tb(r["mw"], r["sg"])
        r["tc"], r["pc"], r["omega"] = (float(v) for v in kesler_lee(tb, r["sg"]))
        r["vc"] = float(hall_yarborough_vc(r["mw"], r["sg"]))
    for name, lo, hi in groups:
        mem = [r for r in scn if lo <= carbon_number(r["name"]) and (hi is None or carbon_number(r["name"]) <= hi)]
        if not mem:
            continue
        z = np.array([r["z"] for r in mem])
        w = z / z.sum()
        m = np.array([r["mw"] for r in mem])
        sg = np.array([r["sg"] for r in mem])
        out.append(dict(name=name, z=float(z.sum()), mw=float(w @ m), sg=float(np.sum(w * m) / np.sum(w * m / sg)),
                        tc=float(w @ [r["tc"] for r in mem]), pc=float(w @ [r["pc"] for r in mem]),
                        omega=float(w @ [r["omega"] for r in mem]), vc=float(w @ [r["vc"] for r in mem]),
                        kind="pseudo", s=None))
    return out


def default_kij(names, vc, cp_a=None):
    """Binary interaction parameters from bip.csv: listed pairs, '<name>,heavy' for characterised fractions,
    Chueh-Prausnitz for C1 with characterised fractions (cp_a overrides the table's A, e.g. when tuning)."""
    tab = {}
    cp = {}
    for r in read_table("bip.csv"):
        if r["j"].startswith("heavy_cp"):
            cp[r["j"][-1]] = float(r["kij"])
        else:
            tab[(r["i"], r["j"])] = tab[(r["j"], r["i"])] = float(r["kij"])
    n = len(names)
    k = np.zeros((n, n))
    heavy = [nm not in PURE for nm in names]
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            na, nb = names[a], names[b]
            if (na, nb) in tab:
                k[a, b] = tab[(na, nb)]
            elif heavy[b] and (na, "heavy") in tab:
                k[a, b] = tab[(na, "heavy")]
            elif heavy[a] and (nb, "heavy") in tab:
                k[a, b] = tab[(nb, "heavy")]
            elif {na, nb} & {"C1"} and (heavy[a] or heavy[b]):
                v1, v2 = vc[a], vc[b]
                k[a, b] = (cp["A"] if cp_a is None else cp_a) * (1 - (2 * (v1 * v2) ** (1 / 6) / (v1 ** (1 / 3) + v2 ** (1 / 3))) ** cp["B"])
    return k


def fluid(rows, kij=None, form="pr78"):
    """Fluid and feed composition from lumped rows. Shifts: defined components s * b (PR, tabulated s) or Peneloux's
    Rackett rule (SRK); characterised fractions so that the EOS liquid density at 15 degC, 1 atm equals the
    fraction's SG (x 999.0 kg/m3)."""
    names = [r["name"] for r in rows]
    z = np.array([r["z"] for r in rows])
    mw = np.array([r["mw"] for r in rows])
    tc, pc, om, vc = (np.array([r[k] for r in rows], float) for k in ("tc", "pc", "omega", "vc"))
    k = default_kij(names, vc) if kij is None else kij
    f = FORMS[form]
    b = f["omega_b"] * R * tc / pc
    if f["rackett"]:
        z_ra = 0.29056 - 0.08775 * om                              # Yamada & Gunn
        shift = 0.40768 * (0.29441 - z_ra) * R * tc / pc           # Peneloux et al. (1982)
    else:
        shift = np.array([(r["s"] * bb if r.get("s") is not None else 0.0) for r, bb in zip(rows, b)])
    sg = np.array([r["sg"] if r["kind"] != "defined" else np.nan for r in rows], float)
    fl = Fluid(names, mw, tc, pc, om, vc, shift, k, sg=sg, form=form)
    fit_shifts(fl)
    return fl, z / z.sum()


def fit_shifts(fl):
    """Set the shift of every characterised component so its pure liquid density at 15 degC, 1 atm is SG x 999."""
    for i in np.flatnonzero(np.isfinite(fl.sg)):
        x = np.zeros(fl.n)
        x[i] = 1.0
        v_eos, _ = fl.copy(shift=np.zeros(fl.n), shift_dt=np.zeros(fl.n)).molar_volume(x, P_STD, T_STD, "liq")
        fl.shift[i] = v_eos - fl.mw[i] / (fl.sg[i] * 999.0)
    fl._cache_t = None
    return fl
