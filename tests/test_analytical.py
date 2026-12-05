"""Compare the simulator with analytical solutions."""
import numpy as np
from scipy.optimize import brentq

from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control


# ---------------------------------------------------------------- helpers
def _relperm(**kw):
    rp = {"swc": 0.2, "sorw": 0.2, "sorg": 0.1, "sgc": 0.05, "krw_max": 0.5, "kro_max": 1.0,
          "krg_max": 0.8, "nw": 2.0, "now": 2.0, "ng": 2.0, "nog": 2.0}
    rp.update(kw)
    return rp


def _schedule(t_ends, controls):
    return [ReportStep(t_end=float(t), controls=controls) for t in t_ends]


# ------------------------------------------------------- Buckley-Leverett
def test_buckley_leverett_waterflood():
    nx = 200
    cfg = {
        "units": "field",
        "grid": {"nx": nx, "ny": 1, "nz": 1, "dx": 5.0, "dy": 100.0, "dz": 50.0, "top": 5000.0,
                 "porosity": 0.2, "permx": 500.0},
        "rock": {"compressibility": 0.0},
        "pvt": {"source": "correlations", "api": 30, "gas_gravity": 0.7, "temperature": 150, "pb": 300,
                "water_compressibility": 1e-7, "co": 1e-7},
        "relperm": _relperm(),
        "initial": {"datum_depth": 5025, "datum_pressure": 3000, "owc": 9000},
        "wells": [{"name": "I", "type": "injector", "i": 1, "j": 1},
                  {"name": "P", "type": "producer", "i": nx, "j": 1}],
        "simulation": {"dt_max": 2.0, "ds_target": 0.05},
    }
    m = build_model(cfg)
    u = m.units
    sim = m.simulator(store_maps=True)
    pv = float(np.sum(m.grid.pv0))
    q_res = 0.25 * pv / 100.0                    # 0.25 PV per 100 days (rm3/d)
    bw = 1.0 / sim.pvt.water(np.array([m.init.p.mean()]))[0][0]
    ctl = {"I": Control("rate", q_res / bw, u.to_internal(10000, "pressure")),
           "P": Control("bhp", u.to_internal(3000, "pressure"))}
    res = sim.run(_schedule([100.0], ctl))

    # analytical BL with the simulator's own fluid properties
    p = np.array([float(res.field["pressure"][-1])])
    _, muw = sim.pvt.water(p)
    rs = np.array([m.init.rs_oil])
    _, muo = sim.pvt.oil(p, rs, np.array([False]))
    muw, muo = float(muw[0]), float(muo[0])
    rp = sim.rp
    S = np.linspace(rp.swc, 1.0 - rp.sorw, 4001)
    fw = (rp.krw(S) / muw) / (rp.krw(S) / muw + rp.krow(S) / muo)
    dfw = np.gradient(fw, S)
    # front saturation: tangent from (Swc, 0)
    sf = S[np.argmax(fw[1:] / (S[1:] - rp.swc)) + 1]
    pvi = float(res.field["cum_water_inj"][-1]) * bw / pv
    xd = (np.arange(nx) + 0.5) / nx
    s_an = np.full(nx, rp.swc)
    behind = S >= sf
    xs = pvi * dfw[behind]
    order = np.argsort(xs)
    inside = xd <= pvi * np.interp(sf, S, dfw)
    s_an[inside] = np.interp(xd[inside], xs[order], S[behind][order])
    s_sim = res.maps[-1]["sw"].astype(float)

    l1 = np.mean(np.abs(s_sim - s_an))
    mid = 0.5 * (rp.swc + sf)
    x_front_sim = xd[np.argmax(s_sim < mid)]
    x_front_an = pvi * np.interp(sf, S, dfw)
    print("BL: mean |dSw| = %.4f, front sim %.3f vs analytical %.3f" % (l1, x_front_sim, x_front_an))
    assert l1 < 0.02, "mean |Sw_sim - Sw_BL| = %.4f" % l1
    # upstream weighting smears the shock slightly ahead of the analytical front
    assert abs(x_front_sim - x_front_an) < 0.06, (x_front_sim, x_front_an)


# ---------------------------------------------------------- closed tank
def test_closed_tank_material_balance():
    """Single cell, undersaturated oil, constant rate: pressure follows exact material balance."""
    cfg = {
        "units": "field",
        "grid": {"nx": 1, "ny": 1, "nz": 1, "dx": 1000, "dy": 1000, "dz": 50, "top": 6000,
                 "porosity": 0.2, "permx": 100},
        "rock": {"compressibility": 5e-6, "ref_pressure": 4000},
        "pvt": {"source": "correlations", "api": 35, "gas_gravity": 0.75, "temperature": 180, "pb": 2000},
        "relperm": _relperm(),
        "initial": {"datum_depth": 6025, "datum_pressure": 4000, "owc": 9000},
        "wells": [{"name": "P", "type": "producer", "i": 1, "j": 1}],
    }
    m = build_model(cfg)
    u = m.units
    sim = m.simulator()
    q = u.to_internal(60.0, "oil_rate")
    ctl = {"P": Control("orat", q, u.to_internal(500, "pressure"))}
    times = np.arange(30.0, 541.0, 30.0)
    res = sim.run(_schedule(times, ctl))

    pv0, cr, pref = float(m.grid.pv0[0]), m.cr, m.p_ref
    rs = m.init.rs_oil
    sw0, p0 = float(m.init.sw[0]), float(m.init.p[0])
    pvt = sim.pvt

    def pv(p):
        return pv0 * np.exp(cr * (p - pref))

    def bw(p):
        return float(pvt.water(np.array([p]))[0][0])

    def bo(p):
        return float(pvt.oil(np.array([p]), np.array([rs]), np.array([False]))[0][0])

    W0 = pv(p0) * sw0 * bw(p0)
    O0 = pv(p0) * (1 - sw0) * bo(p0)
    for t, p_sim in zip(res.t, res.field["pressure_pv"]):
        def f(p):
            sw = W0 / (pv(p) * bw(p))
            return pv(p) * (1 - sw) * bo(p) - (O0 - q * t)
        p_an = brentq(f, 100.0, p0 + 1.0)
        assert abs(p_sim - p_an) < 1e-3 * p_an, (t, p_sim, p_an)
    assert float(res.field["pressure"][-1]) > float(m.init.pb_oil)  # stayed undersaturated
    assert np.allclose(res.wells["P"]["oil_rate"], q, rtol=1e-5)


# ------------------------------------------------------------- gas p/z
def test_gas_reservoir_pz_straight_line():
    cfg = {
        "units": "metric",
        "grid": {"nx": 7, "ny": 7, "nz": 1, "dx": 200, "dy": 200, "dz": 20, "top": 2000,
                 "porosity": 0.2, "permx": 50},
        "rock": {"compressibility": 0.0},
        "pvt": {"source": "correlations", "api": 40, "gas_gravity": 0.65, "temperature": 90, "pb": 50,
                "water_compressibility": 1e-7},
        "relperm": _relperm(),
        "initial": {"datum_depth": 2010, "datum_pressure": 250, "owc": 2500, "goc": 2500},
        "wells": [{"name": "G", "type": "producer", "i": 4, "j": 4}],
    }
    m = build_model(cfg)
    sim = m.simulator()
    giip = sim._inplace(sim.state)["gip_free"]
    q = giip / (365.0 * 6)                      # deplete ~ 1/6 of GIIP per year
    ctl = {"G": Control("grat", q, 20.0)}
    res = sim.run(_schedule(np.arange(91.25, 365.0 * 3 + 1, 91.25), ctl))
    gp = res.field["cum_gas"]
    bg = np.array([float(sim.pvt.gas(np.array([p]))[0][0]) for p in res.field["pressure"]])  # ~ p/z
    slope, intercept = np.polyfit(gp, bg, 1)
    giip_est = -intercept / slope
    assert abs(giip_est / giip - 1.0) < 0.01, (giip_est, giip)
    # material balance closes exactly in the simulator
    gip_now = res.field["gip_free"][-1] + res.field["gip_sol"][-1]
    gip0 = res.initial["gip_free"] + res.initial["gip_sol"]
    assert abs(gip0 - gip_now - gp[-1]) < 1e-5 * gip0
