"""Hydrostatic equilibrium initialisation (pressure, saturations, Rs, and Rv with vaporised oil)."""
from dataclasses import dataclass

import numpy as np

from .units import GRAVITY


@dataclass
class InitialState:
    p: np.ndarray        # oil-phase pressure (bar)
    sw: np.ndarray
    sg: np.ndarray
    rs: np.ndarray       # sm3/sm3
    sat: np.ndarray      # True: hydrocarbon state "saturated" (primary var = Sg)
    x: np.ndarray        # third primary variable: Sg (sat) or Rs (undersat)
    owc: float
    goc: float
    rs_oil: float
    pb_oil: float
    ug: np.ndarray = None  # True: "undersaturated gas" (primary var = Rv); only with vaporised oil
    rv: np.ndarray = None  # vaporised oil of the gas (sm3/sm3)
    rv_gas: float = 0.0    # the initial gas's Rv given in the config (0: saturated, or no vaporised oil)


def _gas_rv(pvt, p, rv_gas):
    """Rv of the initial gas at p: the given rv_gas where the gas can hold it, else saturated."""
    rv_s = pvt.rv_sat(p)
    return np.minimum(rv_gas, rv_s) if rv_gas > 0 else rv_s


def _phase_density(pvt, phase, p, rs, rv_gas=0.0):
    if phase == "water":
        bw, _ = pvt.water(p)
        return pvt.rho_w_sc * bw
    if phase == "gas":
        if getattr(pvt, "has_rv", False):
            rv = _gas_rv(pvt, p, rv_gas)
            bg, _ = pvt.gas(p, rv)
            return (pvt.rho_g_sc + pvt.rho_o_sc * rv) * bg
        bg, _ = pvt.gas(p)
        return pvt.rho_g_sc * bg
    rs_s = pvt.rs_sat(p)
    r = np.minimum(rs, rs_s)
    sat = r >= rs_s - 1e-12
    bo, _ = pvt.oil(p, r, sat)
    return (pvt.rho_o_sc + pvt.rho_g_sc * r) * bo


def _integrate(pvt, phase, z0, p0, zgrid, rs, rv_gas=0.0):
    """Hydrostatic pressure profile of `phase` through (z0, p0) on zgrid (increasing)."""
    p = np.empty_like(zgrid)
    i0 = int(np.clip(np.searchsorted(zgrid, z0), 0, len(zgrid) - 1))

    def step(pp, z_from, z_to):
        dz = z_to - z_from
        rho1 = _phase_density(pvt, phase, np.array([pp]), rs, rv_gas)[0]
        pm = pp + 0.5 * GRAVITY * rho1 * dz
        rho2 = _phase_density(pvt, phase, np.array([pm]), rs, rv_gas)[0]
        return pp + GRAVITY * rho2 * dz

    p[i0] = step(p0, z0, zgrid[i0])
    for i in range(i0 + 1, len(zgrid)):
        p[i] = step(p[i - 1], zgrid[i - 1], zgrid[i])
    for i in range(i0 - 1, -1, -1):
        p[i] = step(p[i + 1], zgrid[i + 1], zgrid[i])
    return p


def _swatinit(grid, relperm, scfg, pc, sw, sg, base_dir):
    """Initial water saturation from a map (like ECLIPSE SWATINIT): in each cell above the contact (Pc > 0 at its
    centre) with a given Sw above Swc, Sw is that value and the cell's Pcow curve is scaled (pcow_max per cell) so
    that Pcow(Sw) is the capillary pressure there, so the initial state stays in equilibrium. Below Swc, Sw = Swc and
    the curve is left as it is. Gas-water systems only.
        initial.swatinit: {file: sw.txt}     nx*ny*nz values (i fastest), or nx*ny per column, or a scalar
                          max_pc: 50          cap on the scaled pcow_max (bar), for Sw close to 1
    """
    import os
    if isinstance(scfg, dict) and "file" in scfg:
        a = np.loadtxt(os.path.join(base_dir, scfg["file"]), comments=("#", "--")).ravel()
    else:
        a = np.atleast_1d(np.asarray(scfg.get("value", scfg) if isinstance(scfg, dict) else scfg, float))
    nxy = grid.nx * grid.ny
    if a.size == 1:
        target = np.full(grid.n, float(a[0]))
    elif a.size == grid.n_total:
        target = a[grid.full_index]
    elif a.size == nxy:
        target = a[grid.i + grid.nx * grid.j]
    else:
        raise ValueError("initial.swatinit must have 1, %d or %d values, got %d" % (nxy, grid.n_total, a.size))
    for b in (scfg.get("boxes") or []) if isinstance(scfg, dict) else []:
        # boxes: [{name, i, j, k, value: 0.6} or {..., min: 0.5}] (1-based inclusive ranges, a missing axis = all):
        # the target Sw in the box is set to `value`, or raised to at least `min` (e.g. a wetter zone)
        bad = [key for key in b if key not in ("name", "i", "j", "k", "value", "min")]
        if bad or ("value" in b) == ("min" in b):
            raise ValueError("initial.swatinit.boxes %r: give one of value / min and i, j, k ranges (got %s)" % (
                b.get("name"), ", ".join(b)))
        sel = np.ones(grid.n, bool)
        for ax, v in (("i", grid.i), ("j", grid.j), ("k", grid.k)):
            if ax in b:
                lo, hi = b[ax]
                sel &= (v + 1 >= int(lo)) & (v + 1 <= int(hi))
        target = target.copy()
        target[sel] = float(b["value"]) if "value" in b else np.maximum(target[sel], float(b["min"]))
    max_pc = float(scfg.get("max_pc", 50.0)) if isinstance(scfg, dict) else 50.0
    swc, e = relperm.swc, relperm.pcow_exp
    pmax = np.broadcast_to(np.asarray(relperm.pcow_max, float), (grid.n,)).copy()
    use = (pc > 0.0) & np.isfinite(target) & (target > swc) & (sg > 0.0)
    swn = np.clip((target - swc) / (1.0 - swc), 0.0, 1.0 - 1e-6)
    pmax[use] = np.minimum(pc[use] / (1.0 - swn[use]) ** e, max_pc)
    relperm.pcow_max = pmax
    relperm.swatinit = np.where(use, target, np.nan)
    sw_new = np.where(use, np.minimum(relperm.sw_from_pcow(pc), 1.0), sw)
    sg_new = np.where(use, 1.0 - sw_new, sg)
    return sw_new, sg_new


def equilibrate(grid, pvt, relperm, cfg, units, n_sub=20):
    datum_z = units.to_internal(float(cfg["datum_depth"]), "length")
    datum_p = units.to_internal(float(cfg["datum_pressure"]), "pressure")
    owc = units.to_internal(float(cfg["owc"]), "length") if cfg.get("owc") is not None else 1e9
    goc = units.to_internal(float(cfg["goc"]), "length") if cfg.get("goc") is not None else -1e9
    goc = min(goc, owc)
    oil_zone = goc < owc

    zmin = min(grid.top.min(), datum_z, owc if owc < 1e8 else grid.top.min(), goc if goc > -1e8 else grid.top.min())
    zmax = max((grid.top + grid.dz).max(), datum_z, owc if owc < 1e8 else 0.0, goc if goc > -1e8 else 0.0)
    zgrid = np.linspace(zmin - 1.0, zmax + 1.0, int(np.clip((zmax - zmin) / 0.5, 200, 600)))

    rs_oil = pvt.rsi if pvt.rsi is not None else 0.0
    has_rv = getattr(pvt, "has_rv", False)
    # the initial gas's vaporised oil: given (an undersaturated gas, above its dew point), else saturated
    rv_gas = units.to_internal(float(cfg["rv"]), "ogr") if has_rv and cfg.get("rv") is not None else 0.0
    if datum_z < goc:
        zone = "gas"
    elif datum_z < owc:
        zone = "oil"
    else:
        zone = "water"

    # iterate because oil density depends on Rs, and Rs (gas cap) on p at GOC
    for _ in range(6):
        if zone == "oil":
            po = _integrate(pvt, "oil", datum_z, datum_p, zgrid, rs_oil)
            p_goc = np.interp(goc, zgrid, po)
            p_owc = np.interp(owc, zgrid, po)
            pg = _integrate(pvt, "gas", goc, p_goc, zgrid, rs_oil, rv_gas) if goc > -1e8 else po.copy()
            pw = _integrate(pvt, "water", owc, p_owc, zgrid, rs_oil) if owc < 1e8 else po - 1e3
        elif zone == "gas":
            pg = _integrate(pvt, "gas", datum_z, datum_p, zgrid, rs_oil, rv_gas)
            if oil_zone:
                p_goc = np.interp(goc, zgrid, pg)
                po = _integrate(pvt, "oil", goc, p_goc, zgrid, rs_oil)
                p_owc = np.interp(owc, zgrid, po)
            else:
                po = pg.copy()
                p_owc = np.interp(owc, zgrid, pg)
            pw = _integrate(pvt, "water", owc, p_owc, zgrid, rs_oil) if owc < 1e8 else pg - 1e3
        else:
            pw = _integrate(pvt, "water", datum_z, datum_p, zgrid, rs_oil)
            p_owc = np.interp(owc, zgrid, pw)
            if oil_zone:
                po = _integrate(pvt, "oil", owc, p_owc, zgrid, rs_oil)
                p_goc = np.interp(goc, zgrid, po)
                pg = _integrate(pvt, "gas", goc, p_goc, zgrid, rs_oil, rv_gas) if goc > -1e8 else po.copy()
            else:
                pg = _integrate(pvt, "gas", owc, p_owc, zgrid, rs_oil, rv_gas)
                po = pg.copy()
        if oil_zone and goc > -1e8 and goc > zgrid[0]:
            # oil at the gas-oil contact is saturated
            new_rs = float(pvt.rs_sat(np.array([np.interp(goc, zgrid, po)]))[0])
            if abs(new_rs - rs_oil) < 1e-8 * max(1.0, rs_oil):
                rs_oil = new_rs
                break
            rs_oil = new_rs
        else:
            break
    if not oil_zone:
        po = pg.copy()

    # ---- sub-sample each cell vertically and average saturations
    n = grid.n
    frac = (np.arange(n_sub) + 0.5) / n_sub
    zs = grid.top[:, None] + grid.dz[:, None] * frac[None, :]            # (n, n_sub)
    po_s, pw_s, pg_s = (np.interp(zs, zgrid, a) for a in (po, pw, pg))
    pcow = np.where(zs < owc, po_s - pw_s, -1.0) if oil_zone else np.where(zs < owc, pg_s - pw_s, -1.0)
    sw_s = relperm.sw_from_pcow(pcow)
    if oil_zone:
        pcog = np.where(zs < goc, pg_s - po_s, -1.0)
        sg_s = relperm.sg_from_pcog(pcog, sw_s)
    else:
        sg_s = np.where(zs < owc, 1.0 - sw_s, 0.0)
    sw = sw_s.mean(axis=1)
    sg = sg_s.mean(axis=1)
    if cfg.get("swatinit") is not None and not oil_zone:
        sw, sg = _swatinit(grid, relperm, cfg["swatinit"], np.interp(grid.depth, zgrid, pg) -
                           np.interp(grid.depth, zgrid, pw), sw, sg, cfg.get("_base_dir", "."))
    so = np.clip(1.0 - sw - sg, 0.0, 1.0)
    sw = 1.0 - sg - so

    zc = grid.depth
    # primary pressure: oil pressure (with zero capillary pressure = phase pressure of the zone)
    p = np.where(zc < goc, np.interp(zc, zgrid, pg) - relperm.pcog(sg),
                 np.where(zc < owc, np.interp(zc, zgrid, po), np.interp(zc, zgrid, pw) + relperm.pcow(sw)))
    if not oil_zone:
        p = np.where(zc < owc, np.interp(zc, zgrid, pg), np.interp(zc, zgrid, pw))

    rs_sat = pvt.rs_sat(p)
    rs = np.minimum(rs_oil, rs_sat)
    sat = (sg > 1e-10) | (so < 1e-6) | (rs >= rs_sat * (1.0 - 1e-9))
    rs = np.where(sat, rs_sat, rs)
    x = np.where(sat, sg, rs)
    ug = np.zeros(grid.n, bool)
    rv = np.zeros(grid.n)
    if has_rv:
        rv_s = pvt.rv_sat(p)
        rv = _gas_rv(pvt, p, rv_gas)
        # gas without oil that holds less than it could: undersaturated gas, Rv the third unknown
        ug = (sg > 1e-10) & (so < 1e-6) & (rv < rv_s * (1.0 - 1e-9))
        sat = sat & ~ug
        x = np.where(ug, rv, x)
        rv = np.where(sat & (sg > 1e-10), rv_s, rv)
    pb_oil = float(pvt.pb_from_rs(np.array([rs_oil]))[0]) if rs_oil > 0 else 0.0
    return InitialState(p=p, sw=sw, sg=sg, rs=rs, sat=sat, x=x, owc=owc, goc=goc,
                        rs_oil=rs_oil, pb_oil=pb_oil, ug=ug, rv=rv, rv_gas=rv_gas)


_BOX_KEYS = ("name", "i", "j", "k")


def equilibrate_regions(grid, pvt, relperm, cfg, units, n_sub=20):
    """equilibrate() per region, for two kinds of region that may be combined:
      * PVT regions (a RegionPVT, pvt.regions): each region's cells with that region's fluid;
      * equilibration regions (initial.regions, like EQLNUM): boxes (1-based inclusive i / j / k ranges, a later box
        overrides an earlier one) that override any of the initial section's settings, e.g. the contacts:
            initial:
              datum_depth: 2818.65, datum_pressure: 372.7, owc: 2822.5, goc: 2822.5
              regions:
                - {name: south, i: [1, 20], owc: 2834.0, goc: 2834.0}
        cells in no box take the initial section itself.
    Each cell is equilibrated with its own fluid and its own region's settings (the hydrostatic columns are
    computed per combination and each cell takes its own). With a datum in the gas and the same datum in all
    regions, the gas pressure is one column and only the water below each region's contact differs."""
    from .pvt import pvt_region_index
    eql = cfg.get("regions") or []
    tables = list(pvt.tables) if hasattr(pvt, "tables") else [pvt]
    pmasks = list(pvt.masks) if hasattr(pvt, "tables") else [np.ones(grid.n, bool)]
    if not eql and len(tables) == 1:
        return equilibrate(grid, pvt, relperm, cfg, units, n_sub)
    base = {k: v for k, v in cfg.items() if k != "regions"}
    ecfgs = [base] + [dict(base, **{k: v for k, v in r.items() if k not in _BOX_KEYS}) for r in eql]
    eidx = pvt_region_index(eql, grid)
    pmax0 = relperm.pcow_max
    swi0 = getattr(relperm, "swatinit", None)
    init = None
    pm = np.array(np.broadcast_to(np.asarray(pmax0, float), (grid.n,)), float)
    scaled = False
    sw_init = None
    for e, ecfg in enumerate(ecfgs):
        for t, table in enumerate(tables):
            m = (eidx == e) & pmasks[t]
            if not m.any() and not (e == 0 and t == 0):
                continue
            relperm.pcow_max = pmax0
            if swi0 is None and hasattr(relperm, "swatinit"):
                del relperm.swatinit
            part = equilibrate(grid, table, relperm, ecfg, units, n_sub)
            if init is None:
                init = part
            else:
                for f in ("p", "sw", "sg", "rs", "sat", "x", "ug", "rv"):
                    setattr(init, f, np.where(m, getattr(part, f), getattr(init, f)))
            if np.ndim(relperm.pcow_max):            # SWATINIT scaled the curves: per cell, per region
                scaled = True
                pm[m] = np.asarray(relperm.pcow_max, float)[m]
            else:
                pm[m] = float(relperm.pcow_max)
            swi = getattr(relperm, "swatinit", None)
            if swi is not None:
                if sw_init is None:
                    sw_init = np.array(np.broadcast_to(np.asarray(swi, float), (grid.n,)), float)
                sw_init[m] = np.asarray(swi, float)[m]
    relperm.pcow_max = pm if scaled else pmax0
    if sw_init is not None:
        relperm.swatinit = sw_init
    return init
