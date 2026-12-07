"""Laboratory PVT experiments simulated with an EOS Fluid, and black-oil tables through a separator train.

Units: bar, degC at the interface (K inside the EOS), m3, Sm3 at 15 degC / 1.01325 bar.

    cme(fl, z, t_c, pressures)                  relative volume V / Vsat, and the saturation pressure
    differential_liberation(fl, z, t_c, steps)  Bod, Rsd, oil density, gas Z and Bg per step
    separator(fl, z, stages)                    GOR, stock-tank oil density, gas gravity, STO volume per mole feed
    single_flash(fl, z, t_c)                    one stage to 1 atm
    grading(fl, z0, p0, h0, t_c, depths)        isothermal gravity-chemical equilibrium (composition vs depth)
    black_oil(fl, z, t_c, pressures, stages)    resim tables: saturated (p, Rs, Bo, mu_o), (p, Bg, mu_g), co, c_mu
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .eos import P_STD, R, T_STD, V_STD

K0 = 273.15
G = 9.80665
AIR_MW = 28.9647


def _tk(t_c):
    return t_c + K0


def cme(fl, z, t_c, pressures, psat=None):
    t = _tk(t_c)
    ps = fl.bubble_point(z, t) if psat is None else psat
    vs = fl.molar_volume(z, ps, t, "liq")[0]
    out = []
    for p in pressures:
        f = fl.flash(z, p, t)
        if f.phases == 1:
            v = f.v_liq if f.beta == 0 else f.v_vap
        else:
            v = (1 - f.beta) * f.v_liq + f.beta * f.v_vap
        out.append(v / vs)
    return ps, np.array(out)


def separator(fl, z, stages):
    """Feed z (1 kmol) through stages [(p bar, t degC), ...]; the last stage's liquid is the stock-tank oil,
    measured at 15 degC / 1 atm. Returns dict: gor (Sm3/Sm3), sto_m3 (per kmol feed), sto_density (kg/m3),
    gas_gravity (all gas), gas_sm3, x_sto, gas (list of per-stage moles and compositions)."""
    feed, n = np.asarray(z, float) / np.sum(z), 1.0
    gas_moles, gas_mass, stage_gas = 0.0, 0.0, []
    for p, t_c in stages:
        f = fl.flash(feed, p, _tk(t_c))
        beta = f.beta if f.phases == 2 else (0.0 if f.beta == 0 else 1.0)
        ng = n * beta
        gas_moles += ng
        gas_mass += ng * float(f.y @ fl.mw)
        stage_gas.append((ng, f.y))
        feed, n = f.x, n * (1 - beta)
    rho_sto = fl.density(feed, P_STD, T_STD, "liq")
    sto_m3 = n * float(feed @ fl.mw) / rho_sto
    gas_sm3 = gas_moles * V_STD
    return dict(gor=gas_sm3 / sto_m3, sto_m3=sto_m3, sto_density=rho_sto, gas_sm3=gas_sm3,
                gas_gravity=(gas_mass / gas_moles) / AIR_MW if gas_moles > 0 else np.nan,
                x_sto=feed, sto_moles=n, gas=stage_gas)


def single_flash(fl, z, t_c=15.0):
    return separator(fl, z, [(P_STD, t_c)])


def differential_liberation(fl, z, t_c, pressures, residual_t_c=15.0):
    """Differential liberation at t_c from the bubble point down through `pressures` (the last ~1 atm). Each
    step removes all gas. Bod, Rsd per volume of residual oil at residual_t_c and 1 atm."""
    t = _tk(t_c)
    oil, n = np.asarray(z, float) / np.sum(z), 1.0
    v_oil, rho, gas_std, bg, zg, comps = [], [], [], [], [], []
    pb = fl.bubble_point(oil, t)
    v_oil.append(n * fl.molar_volume(oil, pb, t, "liq")[0])
    rho.append(fl.density(oil, pb, t, "liq"))
    gas_std.append(0.0)
    bg.append(np.nan)
    zg.append(np.nan)
    comps.append(oil.copy())
    for p in pressures:
        if p >= pb:
            continue
        f = fl.flash(oil, p, t)
        beta = f.beta if f.phases == 2 else 0.0
        ng = n * beta
        gas_std.append(ng * V_STD)
        if ng > 0:
            bg.append(f.v_vap / V_STD)
            zg.append(f.z_vap)
        else:
            bg.append(np.nan)
            zg.append(np.nan)
        oil, n = (f.x, n * (1 - beta)) if f.phases == 2 else (oil, n)
        v_oil.append(n * fl.molar_volume(oil, p, t, "liq")[0])
        rho.append(fl.density(oil, p, t, "liq"))
        comps.append(oil.copy())
    v_res = n * float(oil @ fl.mw) / fl.density(oil, P_STD, _tk(residual_t_c), "liq")
    gas_std = np.array(gas_std)
    rsd = (gas_std[::-1].cumsum()[::-1] - gas_std) / v_res
    p_out = np.r_[pb, [p for p in pressures if p < pb]]
    return dict(p=p_out, pb=pb, bod=np.array(v_oil) / v_res, rsd=rsd, rho=np.array(rho), bg=np.array(bg),
                z=np.array(zg), x=comps)


def grading(fl, z0, p0, h0, t_c, depths, tol=1e-10, maxit=200):
    """Isothermal gravity-chemical equilibrium: ln f_i(h) = ln f_i(h0) + M_i g (h - h0) / (R T), depth h in m,
    positive down. Returns lists of (p, z) at each depth, by successive substitution from the nearest solved depth."""
    t = _tk(t_c)
    z0 = np.asarray(z0, float) / np.sum(z0)
    lp0, _ = fl.ln_phi(z0, p0, t, "liq")
    lnf0 = np.log(z0 * p0) + lp0
    out = []
    order = np.argsort(np.abs(np.asarray(depths) - h0))
    res = {}
    for idx in order:
        h = depths[idx]
        target = lnf0 + fl.mw * G * (h - h0) / (R * 1e5 * t)   # M g dh / RT; R * 1e5: J/(kmol K)
        # nearest solved depth as start
        if res:
            hk = min(res, key=lambda k: abs(k - h))
            p, z = res[hk]
            p = p + (h - hk) * fl.density(z, p, t, "liq") * G * 1e-5
        else:
            p, z = p0, z0.copy()
        for _ in range(maxit):
            # pressure: sum of z = 1 with z_i = f_i / (phi_i p)
            def zsum(pp, zz=z):
                lp, _ = fl.ln_phi(zz, pp, t, "liq")
                return np.sum(np.exp(target - lp) / pp) - 1.0
            p_new = brentq(zsum, 0.5 * p, 1.5 * p, xtol=1e-9)
            lp, _ = fl.ln_phi(z, p_new, t, "liq")
            zn = np.exp(target - lp) / p_new
            zn /= zn.sum()
            err = np.max(np.abs(zn - z)) + abs(p_new - p) * 1e-6
            z, p = zn, p_new
            if err < tol:
                break
        res[h] = (p, z)
        out.append((idx, p, z))
    out.sort()
    return [(p, z) for _, p, z in out]


def black_oil(fl, z, t_c, pressures, stages, mu_vc_mult=None, p_under=None):
    """Black-oil tables for a reservoir simulator (Whitson & Torp 1983): below the bubble point the reservoir oil
    follows differential liberation at t_c; at each pressure the oil, and separately the gas, is taken through
    the separator train. Rs = separator gas / STO, Bo = reservoir oil volume / STO volume, Bg = reservoir gas
    volume / separator gas (Sm3), viscosities by LBC. Above the bubble point: co and c_mu of the feed between
    Pb and p_under (default max(pressures)), as resim's constant undersaturated compressibility and viscosibility.
    Returns dict of arrays and scalars."""
    t = _tk(t_c)
    z = np.asarray(z, float) / np.sum(z)
    pb = fl.bubble_point(z, t)
    ps = np.r_[pb, np.sort([p for p in pressures if p < pb])[::-1]]
    oil = z.copy()
    rows = []
    for k, p in enumerate(ps):
        if k > 0:
            f = fl.flash(oil, p, t)
            if f.phases == 2:
                gas = f.y
                oil = f.x
                v_g = f.v_vap
                sg = separator(fl, gas, stages)
                bg = v_g / sg["gas_sm3"]          # per Sm3 of separator gas (dry-gas table)
                mug = fl.viscosity(gas, p, t, "vap", mu_vc_mult)
            else:
                bg = mug = np.nan
        else:
            bg = mug = np.nan
        so = separator(fl, oil, stages)
        v_o = fl.molar_volume(oil, p, t, "liq")[0]
        rows.append((p, so["gor"], v_o / so["sto_m3"], fl.viscosity(oil, p, t, "liq", mu_vc_mult), bg, mug))
    a = np.array(rows)
    # undersaturated: compressibility and viscosibility of the feed from pb to the highest pressure asked
    p_hi = max(p_under if p_under is not None else max(pressures), pb + 1.0)
    v_b, v_h = fl.molar_volume(z, pb, t, "liq")[0], fl.molar_volume(z, p_hi, t, "liq")[0]
    mu_b, mu_h = fl.viscosity(z, pb, t, "liq", mu_vc_mult), fl.viscosity(z, p_hi, t, "liq", mu_vc_mult)
    co = np.log(v_b / v_h) / (p_hi - pb)
    cmu = np.log(mu_h / mu_b) / (p_hi - pb)
    s0 = separator(fl, z, stages)
    # gas above the bubble point (for the gas table): extend the gas at pb's last liberated composition
    return dict(pb=pb, p=a[:, 0], rs=a[:, 1], bo=a[:, 2], mu_o=a[:, 3], bg=a[:, 4], mu_g=a[:, 5], co=co, cmu=cmu,
                rsi=s0["gor"], bob=a[0, 2], sto_density=s0["sto_density"], gas_gravity=s0["gas_gravity"],
                gas_density_std=s0["gas_gravity"] * AIR_MW / V_STD)
