"""Black-oil PVT: correlations (when you have no lab data) and tabulated PVT.

Black-oil model used here
-------------------------
* Water: slightly compressible,  Bw(p) = Bw_ref * exp(-cw (p - p_ref)).
* Oil:   live oil with dissolved gas Rs.  Saturated properties (Rs, Bo, mu_o)
         are tabulated vs pressure.  Undersaturated oil (p > pb) uses a constant
         compressibility co and viscosibility c_mu:
             1/Bo = 1/Bo(pb) * exp(co (p - pb)),  mu_o = mu_o(pb) * exp(c_mu (p - pb))
* Gas:   Bg(p) and mu_g(p) tabulated.  Dry gas (Rv = 0), or with vaporised oil (gas condensate,
         ECLIPSE's PVTG): Rv_sat(p), and Bg, mu_g of the saturated gas and of the dry gas (Rv = 0) at each
         pressure; between them linear in Rv:
             1/Bg(p, Rv) = 1/Bg_dry(p) + (1/Bg_sat(p) - 1/Bg_dry(p)) * Rv / Rv_sat(p)   (the same for mu_g)

Correlations (field units inside, converted to internal units on output):
    Standing (1947)         Rs and Bo of saturated oil
    Beggs & Robinson (1975) dead and live oil viscosity
    Vasquez & Beggs (1980)  undersaturated oil compressibility and viscosity
    Sutton (1985)           gas pseudo-critical properties
    Dranchuk & Abou-Kassem (1975)  Z-factor
    Lee, Gonzalez & Eakin (1966)   gas viscosity
    McCain (1990)           water FVF and viscosity
"""
import numpy as np
from scipy.optimize import brentq

from . import ad
from .units import PSI_TO_BAR, Units

P_SC_PSIA = 14.696
T_SC_R = 519.67


# ======================================================================
# Correlations (field units: psia, degF, scf/STB, rb/STB, cP)
# ======================================================================
def oil_specific_gravity(api):
    return 141.5 / (131.5 + api)


def standing_rs(p, api, gg, t_f):
    """Standing solution GOR [scf/STB], shifted so Rs(14.7 psia) = 0."""
    def raw(pp):
        return gg * ((pp / 18.2 + 1.4) * 10.0 ** (0.0125 * api - 0.00091 * t_f)) ** 1.2048
    return np.maximum(raw(np.asarray(p, float)) - raw(P_SC_PSIA), 0.0)


def standing_bo(rs, api, gg, t_f):
    go = oil_specific_gravity(api)
    return 0.9759 + 0.00012 * (rs * np.sqrt(gg / go) + 1.25 * t_f) ** 1.2


def beggs_robinson_mu(rs, api, t_f):
    x = 10.0 ** (3.0324 - 0.02023 * api) * t_f ** (-1.163)
    mu_dead = 10.0 ** x - 1.0
    a = 10.715 * (rs + 100.0) ** (-0.515)
    b = 5.44 * (rs + 150.0) ** (-0.338)
    return a * mu_dead ** b


def vasquez_beggs_co(rsb, api, gg, t_f, p):
    return (-1433.0 + 5.0 * rsb + 17.2 * t_f - 1180.0 * gg + 12.61 * api) / (1e5 * p)


def vasquez_beggs_mu_under(mu_b, pb, p):
    m = 2.6 * p ** 1.187 * np.exp(-11.513 - 8.98e-5 * p)
    return mu_b * (p / pb) ** m


def sutton_pseudo_critical(gg):
    tpc = 169.2 + 349.5 * gg - 74.0 * gg ** 2      # degR
    ppc = 756.8 - 131.07 * gg - 3.6 * gg ** 2      # psia
    return tpc, ppc


def dak_z(ppr, tpr):
    """Dranchuk & Abou-Kassem Z-factor for a single (Ppr, Tpr)."""
    a = [0.3265, -1.0700, -0.5339, 0.01569, -0.05165, 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210]
    c1 = a[0] + a[1] / tpr + a[2] / tpr ** 3 + a[3] / tpr ** 4 + a[4] / tpr ** 5
    c2 = a[5] + a[6] / tpr + a[7] / tpr ** 2
    c3 = a[8] * (a[6] / tpr + a[7] / tpr ** 2)

    def f(z):
        rr = 0.27 * ppr / (z * tpr)
        rhs = (1.0 + c1 * rr + c2 * rr ** 2 - c3 * rr ** 5
               + a[9] * (1.0 + a[10] * rr ** 2) * (rr ** 2 / tpr ** 3) * np.exp(-a[10] * rr ** 2))
        return z - rhs

    if ppr < 1e-8:
        return 1.0
    return brentq(f, 0.2, 3.5, xtol=1e-10)


def gas_z(p, gg, t_f):
    tpc, ppc = sutton_pseudo_critical(gg)
    tpr = (t_f + 459.67) / tpc
    return np.array([dak_z(pp / ppc, tpr) for pp in np.atleast_1d(p)])


def gas_bg(p, z, t_f):
    """Gas FVF as a volume ratio [rcf/scf] == [rm3/sm3]."""
    return (P_SC_PSIA / T_SC_R) * z * (t_f + 459.67) / p


def lee_gonzalez_eakin_mu(p, z, gg, t_f):
    t_r = t_f + 459.67
    ma = 28.967 * gg
    rho = 1.4935e-3 * p * ma / (z * t_r)           # g/cc
    k = (9.379 + 0.01607 * ma) * t_r ** 1.5 / (209.2 + 19.26 * ma + t_r)
    x = 3.448 + 986.4 / t_r + 0.01009 * ma
    y = 2.447 - 0.2224 * x
    return 1e-4 * k * np.exp(x * rho ** y)


def mccain_bw(p, t_f):
    dvt = -1.0001e-2 + 1.33391e-4 * t_f + 5.50654e-7 * t_f ** 2
    dvp = (-1.95301e-9 * p * t_f - 1.72834e-13 * p ** 2 * t_f
           - 3.58922e-7 * p - 2.25341e-10 * p ** 2)
    return (1.0 + dvp) * (1.0 + dvt)


def mccain_muw(p, t_f, salinity_wt=0.0):
    s = salinity_wt
    a = 109.574 - 8.40564 * s + 0.313314 * s ** 2 + 8.72213e-3 * s ** 3
    b = 1.12166 - 2.63951e-2 * s + 6.79461e-4 * s ** 2 + 5.47119e-5 * s ** 3 - 1.55586e-6 * s ** 4
    mu1 = a * t_f ** (-b)
    return mu1 * (0.9994 + 4.0295e-5 * p + 3.1062e-9 * p ** 2)


# ======================================================================
# PVT object used by the simulator (internal units)
# ======================================================================
class PVT:
    """Black-oil PVT evaluated on AD or plain numpy arrays (internal units)."""

    def __init__(self, oil_p, oil_rs, oil_bo, oil_mu, gas_p, gas_bg, gas_mu,
                 bw_ref, cw, muw, cvw, pw_ref, co, cmu,
                 rho_o_sc, rho_g_sc, rho_w_sc, pb=None, rsi=None, meta=None,
                 gas_rv=None, gas_bg_dry=None, gas_mu_dry=None):
        o = np.argsort(oil_p)
        self.oil_p = np.asarray(oil_p, float)[o]
        self.oil_rs = np.asarray(oil_rs, float)[o]
        self.oil_b = 1.0 / np.asarray(oil_bo, float)[o]
        self.oil_mu = np.asarray(oil_mu, float)[o]
        g = np.argsort(gas_p)
        self.gas_p = np.asarray(gas_p, float)[g]
        self.gas_b = 1.0 / np.asarray(gas_bg, float)[g]
        self.gas_mu = np.asarray(gas_mu, float)[g]
        # vaporised oil: saturated Rv per gas pressure, and the dry gas (Rv = 0); without the dry gas's own
        # values the saturated ones are taken for it (lean gas: Bg hardly depends on Rv)
        self.has_rv = gas_rv is not None
        if self.has_rv:
            self.gas_rv = np.asarray(gas_rv, float)[g]
            if np.any(self.gas_rv <= 0):
                raise ValueError("Gas table: Rv_sat must be positive (use a dry-gas table for Rv = 0)")
            self.gas_b_dry = 1.0 / np.asarray(gas_bg if gas_bg_dry is None else gas_bg_dry, float)[g]
            self.gas_mu_dry = np.asarray(gas_mu if gas_mu_dry is None else gas_mu_dry, float)[g]
        if np.any(np.diff(self.oil_rs) <= 0):
            raise ValueError("Saturated oil table: Rs must increase strictly with pressure")
        self.bw_ref, self.cw, self.muw, self.cvw, self.pw_ref = bw_ref, cw, muw, cvw, pw_ref
        self.co, self.cmu = co, cmu
        self.rho_o_sc, self.rho_g_sc, self.rho_w_sc = rho_o_sc, rho_g_sc, rho_w_sc
        self.pb = pb
        self.rsi = rsi
        self.meta = meta or {}

    # ---- oil
    def rs_sat(self, p):
        return ad.interp(p, self.oil_p, self.oil_rs)

    def pb_from_rs(self, rs):
        return ad.interp(rs, self.oil_rs, self.oil_p)

    def oil(self, p, rs, sat):
        """Return (b_o = 1/Bo, mu_o).  `sat` marks cells where p is the bubble point."""
        pb = ad.where(sat, p, self.pb_from_rs(rs))
        b_b = ad.interp(pb, self.oil_p, self.oil_b)
        mu_b = ad.interp(pb, self.oil_p, self.oil_mu)
        dp = p - pb
        return b_b * ad.exp(self.co * dp), mu_b * ad.exp(self.cmu * dp)

    # ---- water
    def water(self, p):
        dp = p - self.pw_ref
        bw = (1.0 / self.bw_ref) * ad.exp(self.cw * dp)
        mu = self.muw * ad.exp(self.cvw * dp)
        return bw, mu

    # ---- gas
    def rv_sat(self, p):
        """Vaporised oil of the saturated gas (sm3 oil / sm3 gas); zero for a dry gas."""
        if not self.has_rv:
            return 0.0 * p
        return ad.interp(p, self.gas_p, self.gas_rv)

    def gas(self, p, rv=None):
        """(b_g = 1/Bg, mu_g) at p; with vaporised oil, of gas carrying rv (None: the saturated gas)."""
        b_sat, mu_sat = ad.interp(p, self.gas_p, self.gas_b), ad.interp(p, self.gas_p, self.gas_mu)
        if not self.has_rv or rv is None:
            return b_sat, mu_sat
        f = rv / self.rv_sat(p)
        b_dry, mu_dry = ad.interp(p, self.gas_p, self.gas_b_dry), ad.interp(p, self.gas_p, self.gas_mu_dry)
        return b_dry + (b_sat - b_dry) * f, mu_dry + (mu_sat - mu_dry) * f

    # ---- convenience (numpy only)
    def Bo(self, p, rs=None):
        p = np.atleast_1d(np.asarray(p, float))
        rs_s = self.rs_sat(p)
        if rs is None:
            rs = rs_s
        rs = np.minimum(np.broadcast_to(rs, p.shape), rs_s)
        sat = rs >= rs_s - 1e-12
        b, _ = self.oil(p, rs, sat)
        return 1.0 / b

    def Bg(self, p):
        b, _ = self.gas(np.atleast_1d(np.asarray(p, float)))
        return 1.0 / b

    def Bw(self, p):
        b, _ = self.water(np.atleast_1d(np.asarray(p, float)))
        return 1.0 / b


# ======================================================================
# Builders
# ======================================================================
class RegionPVT:
    """PVT regions (like ECLIPSE PVTNUM): a PVT object per region and a region index per cell.

    The cell-wise calls (an array with one value per cell) take each cell's own region; any other array (a depth
    grid, a plot) is evaluated with the first region's PVT. subset(cells) gives the same for a set of cells (the
    well perforations). Surface densities are per cell (rho_o_sc, rho_g_sc, rho_w_sc arrays)."""

    def __init__(self, tables, region, names):
        self.tables, self.region, self.names = list(tables), np.asarray(region, np.int64), list(names)
        self.n = self.region.size
        self.has_rv = all(getattr(t, "has_rv", False) for t in self.tables)
        if any(getattr(t, "has_rv", False) for t in self.tables) and not self.has_rv:
            raise ValueError("pvt.regions: either every region has vaporised oil or none")
        self.masks = [self.region == r for r in range(len(self.tables))]
        for a in ("rho_o_sc", "rho_g_sc", "rho_w_sc"):
            v = np.zeros(self.n)
            for t, m in zip(self.tables, self.masks):
                v[m] = getattr(t, a)
            setattr(self, a, v)

    def __getattr__(self, name):          # tables, pb, rsi, cw, meta ...: the first region's
        if name in ("tables", "region", "masks", "n"):
            raise AttributeError(name)
        return getattr(self.tables[0], name)

    def subset(self, cells):
        sub = RegionPVT.__new__(RegionPVT)
        sub.tables, sub.names, sub.has_rv = self.tables, self.names, self.has_rv
        sub.region = self.region[np.asarray(cells)]
        sub.n = sub.region.size
        sub.masks = [sub.region == r for r in range(len(self.tables))]
        for a in ("rho_o_sc", "rho_g_sc", "rho_w_sc"):
            setattr(sub, a, getattr(self, a)[np.asarray(cells)])
        return sub

    def _per_cell(self, x):
        return np.ndim(ad.value(x)) == 1 and np.shape(ad.value(x))[0] == self.n

    def _call(self, method, x, *args):
        if not self._per_cell(x):
            return getattr(self.tables[0], method)(x, *args)
        out = None
        for t, m in zip(self.tables, self.masks):
            if not m.any():
                continue
            r = getattr(t, method)(x, *args)
            if out is None:
                out = r
            elif isinstance(r, tuple):
                out = tuple(ad.where(m, a, b) for a, b in zip(r, out))
            else:
                out = ad.where(m, r, out)
        return out

    def rs_sat(self, p):
        return self._call("rs_sat", p)

    def pb_from_rs(self, rs):
        return self._call("pb_from_rs", rs)

    def oil(self, p, rs, sat):
        return self._call("oil", p, rs, sat)

    def water(self, p):
        return self._call("water", p)

    def rv_sat(self, p):
        return self._call("rv_sat", p)

    def gas(self, p, rv=None):
        return self._call("gas", p, rv)

    def Bo(self, p, rs=None):
        return self.tables[0].Bo(p, rs)

    def Bg(self, p):
        return self.tables[0].Bg(p)

    def Bw(self, p):
        return self.tables[0].Bw(p)


def pvt_region_index(rcfg, grid):
    """pvt.regions: a box per region (1-based inclusive i / j / k ranges, a missing axis = all of it); a later box
    overrides an earlier one; cells in no box are region 0 (the pvt section's own tables)."""
    region = np.zeros(grid.n, np.int64)
    for r, b in enumerate(rcfg, start=1):
        sel = np.ones(grid.n, bool)
        for ax, v in (("i", grid.i), ("j", grid.j), ("k", grid.k)):
            if ax in b:
                lo, hi = b[ax]
                sel &= (v + 1 >= int(lo)) & (v + 1 <= int(hi))
        region[sel] = r
    return region


def build_pvt(cfg, units: Units, p_max_internal, grid=None):
    """Build a PVT object from the `pvt` config section. With `regions` (and the grid), a RegionPVT:
        pvt:
          source: tables, oil_table: ..., gas_table: ..., surface_density: ...      region 0: cells in no box
          regions:                                                                   like PVTNUM
            - {name: north, i: [33, 48], oil_table: north/pvto.csv, gas_table: north/pvtg.csv,
               surface_density: {oil: 780, gas: 0.80, water: 1013}}
    A region takes the pvt section's settings and overrides any it gives (tables, densities, water ...)."""
    if cfg.get("regions"):
        if grid is None:
            raise ValueError("pvt.regions needs the grid")
        base = {k: v for k, v in cfg.items() if k != "regions"}
        tables, names = [build_pvt(base, units, p_max_internal)], ["default"]
        for r in cfg["regions"]:
            rc = dict(base)
            rc.update({k: v for k, v in r.items() if k not in ("name", "i", "j", "k")})
            if "surface_density" in r:
                rc["surface_density"] = dict(base.get("surface_density", {}), **r["surface_density"])
            tables.append(build_pvt(rc, units, p_max_internal))
            names.append(str(r.get("name", "region%d" % len(names))))
        return RegionPVT(tables, pvt_region_index(cfg["regions"], grid), names)
    source = str(cfg.get("source", "correlations")).lower()
    if source == "correlations":
        return _pvt_from_correlations(cfg, units, p_max_internal)
    if source == "tables":
        return _pvt_from_tables(cfg, units)
    raise ValueError("pvt.source must be 'correlations' or 'tables'")


def _pvt_from_correlations(cfg, units, p_max_internal):
    gor = 0.028316846592 / 0.158987294928          # scf/STB -> sm3/sm3
    api = float(cfg.get("api", 40.0))       # only matters if there is oil
    gg = float(cfg["gas_gravity"])
    t_f = units.to_internal(float(cfg["temperature"]), "temperature") * 1.8 + 32.0
    sal = float(cfg.get("water_salinity_wt", 0.0))
    p_max = max(p_max_internal / PSI_TO_BAR * 1.3, 2000.0)

    # bubble point [psia] and initial solution GOR [scf/STB]
    pb = cfg.get("pb")
    rsi = cfg.get("rsi")
    pb = None if pb is None else units.to_internal(float(pb), "pressure") / PSI_TO_BAR
    rsi = None if rsi is None else units.to_internal(float(rsi), "gor") / gor

    # pressure grid for tables (psia), denser at low pressure
    p = np.unique(np.concatenate([np.geomspace(P_SC_PSIA, p_max, 70),
                                  [pb] if pb else []]))
    rs_raw = standing_rs(p, api, gg, t_f)
    scale = 1.0
    if pb is not None and rsi is not None:
        scale = rsi / float(standing_rs(pb, api, gg, t_f))
    elif pb is not None:
        rsi = float(standing_rs(pb, api, gg, t_f))
    elif rsi is not None:
        pb = brentq(lambda pp: float(standing_rs(pp, api, gg, t_f)) - rsi, P_SC_PSIA + 1e-3, 20000.0)
    else:
        # no oil data (e.g. a dry-gas reservoir): use a nearly dead oil
        pb = 100.0
        rsi = float(standing_rs(pb, api, gg, t_f))
    rs = rs_raw * scale
    rs[0] = 0.0
    # make strictly increasing
    rs = np.maximum.accumulate(rs + np.arange(rs.size) * 1e-9)
    bo = standing_bo(rs, api, gg, t_f)
    muo = beggs_robinson_mu(rs, api, t_f)

    p_hi = pb * 1.3 + 500.0
    co = float(np.clip(vasquez_beggs_co(rsi, api, gg, t_f, p_hi), 3e-6, 3e-5))
    mu_b = float(beggs_robinson_mu(rsi, api, t_f))
    mu_hi = float(vasquez_beggs_mu_under(mu_b, pb, p_hi))
    cmu = max(np.log(mu_hi / mu_b) / (p_hi - pb), 0.0)
    if cfg.get("co") is not None:      # user override, in user units (1/psi or 1/bar)
        co = units.to_internal(float(cfg["co"]), "compressibility") * PSI_TO_BAR

    z = gas_z(p, gg, t_f)
    bg = gas_bg(p, z, t_f)
    mug = lee_gonzalez_eakin_mu(p, z, gg, t_f)

    p_ref = float(np.clip(pb, 500, 10000))
    bw_ref = float(mccain_bw(p_ref, t_f))
    muw = float(mccain_muw(p_ref, t_f, sal))
    if cfg.get("water_compressibility") is not None:
        cw = units.to_internal(float(cfg["water_compressibility"]), "compressibility") * PSI_TO_BAR
    else:
        cw = 3.0e-6                                   # 1/psi

    go = oil_specific_gravity(api)
    rho_o_sc = go * 999.014                         # kg/m3
    rho_g_sc = gg * 1.2232
    rho_w_sc = (62.368 + 0.438603 * sal + 1.60074e-3 * sal ** 2) * 16.0184634

    return PVT(
        oil_p=p * PSI_TO_BAR, oil_rs=rs * gor, oil_bo=bo, oil_mu=muo,
        gas_p=p * PSI_TO_BAR, gas_bg=bg, gas_mu=mug,
        bw_ref=bw_ref, cw=cw / PSI_TO_BAR, muw=muw, cvw=0.0, pw_ref=p_ref * PSI_TO_BAR,
        co=co / PSI_TO_BAR, cmu=cmu / PSI_TO_BAR,
        rho_o_sc=rho_o_sc, rho_g_sc=rho_g_sc, rho_w_sc=rho_w_sc,
        pb=pb * PSI_TO_BAR, rsi=rsi * gor,
        meta={"source": "correlations", "api": api, "gas_gravity": gg, "temperature_F": t_f},
    )


def _read_table(path):
    import pandas as pd
    df = pd.read_csv(path, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _pvt_from_tables(cfg, units):
    """Tabulated PVT.  oil_table columns: p, rs, bo, muo (saturated oil);
    gas_table columns: p, bg, mug (dry gas), or with vaporised oil either
        p, bg, mug, rv                                    (Rv_sat; the dry gas taken as the saturated one), or
        p, rv_sat, bg_sat, mug_sat, bg_dry, mug_dry       (ECLIPSE PVTG: saturated and dry gas at each p;
                                                           an rv_dry column, if given, must be zero).
    `vaporized_oil: false` in the config ignores a table's Rv.  Units follow the config unit system
    (field: psia, scf/STB, rb/STB, rb/Mscf, STB/Mscf; metric: bar, sm3/sm3, rm3/sm3, sm3/sm3)."""
    base = cfg.get("_base_dir", ".")
    import os
    ot = _read_table(os.path.join(base, cfg["oil_table"]))
    gt = _read_table(os.path.join(base, cfg["gas_table"]))
    w = cfg.get("water", {})
    dens = cfg["surface_density"]
    p_o = units.to_internal(ot["p"].values, "pressure")
    rs = units.to_internal(ot["rs"].values, "gor")
    p_g = units.to_internal(gt["p"].values, "pressure")
    pvtg = "rv_sat" in gt.columns
    bg = units.to_internal(gt["bg_sat" if pvtg else "bg"].values, "bg")
    mug = gt["mug_sat" if pvtg else "mug"].values
    rv = bg_dry = mug_dry = None
    if cfg.get("vaporized_oil", True) and (pvtg or "rv" in gt.columns):
        rv = units.to_internal(gt["rv_sat" if pvtg else "rv"].values, "ogr")
        if pvtg:
            if "rv_dry" in gt.columns and np.any(gt["rv_dry"].values != 0):
                raise ValueError("PVTG table: rv_dry must be zero (the dry gas)")
            bg_dry = units.to_internal(gt["bg_dry"].values, "bg")
            mug_dry = gt["mug_dry"].values
    pb = cfg.get("pb")
    rsi = cfg.get("rsi")
    pvt = PVT(
        oil_p=p_o, oil_rs=rs, oil_bo=ot["bo"].values, oil_mu=ot["muo"].values,
        gas_p=p_g, gas_bg=bg, gas_mu=mug, gas_rv=rv, gas_bg_dry=bg_dry, gas_mu_dry=mug_dry,
        bw_ref=float(w.get("bw", 1.02)),
        cw=units.to_internal(float(w.get("cw", 3e-6 if units.system == "field" else 4.35e-5)), "compressibility"),
        muw=float(w.get("muw", 0.5)), cvw=0.0,
        pw_ref=units.to_internal(float(w.get("ref_pressure", p_o.max() / 2 / units.factor("pressure"))), "pressure"),
        co=units.to_internal(float(cfg.get("co", 1e-5 if units.system == "field" else 1.45e-4)), "compressibility"),
        cmu=units.to_internal(float(cfg.get("cmu", 0.0)), "compressibility"),
        rho_o_sc=units.to_internal(float(dens["oil"]), "density"),
        rho_g_sc=units.to_internal(float(dens["gas"]), "density"),
        rho_w_sc=units.to_internal(float(dens["water"]), "density"),
        meta={"source": "tables", "vaporized_oil": rv is not None},
    )
    if pb is not None:
        pvt.pb = units.to_internal(float(pb), "pressure")
        pvt.rsi = float(pvt.rs_sat(np.array([pvt.pb]))[0])
    elif rsi is not None:
        pvt.rsi = units.to_internal(float(rsi), "gor")
        pvt.pb = float(pvt.pb_from_rs(np.array([pvt.rsi]))[0])
    return pvt
