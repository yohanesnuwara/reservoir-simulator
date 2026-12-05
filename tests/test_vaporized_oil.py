"""Vaporised oil (Rv): a made-up gas condensate in tables (ECLIPSE PVTG style), metric units."""
import numpy as np
import pytest

from conftest import oil_config
from resim.model import build_model
from resim.simulator import ReportStep
from resim.units import GRAVITY
from resim.wells import Control

P_DEW = 300.0  # bar: the made-up rich gas's dew point


def rv_sat(p):
    """Sm3 condensate per Sm3 gas of the saturated gas: falls below the dew point, rises a little near 0."""
    p = np.asarray(p, float)
    x = np.clip((p - 100.0) / (P_DEW - 100.0), 0.0, 1.0)
    return 3e-5 + 1.2e-4 * x ** 1.5 + 1e-7 * np.clip(100.0 - p, 0.0, None)


def write_tables(d):
    p = np.array([5, 10, 20, 40, 60, 80, 100, 125, 150, 175, 200, 225, 250, 275, 300, 350, 400, 500], float)
    bg_sat = 1.23 / p * (1.0 + 0.0004 * (p - 150.0) ** 2 / 150.0)
    rv = rv_sat(p)
    bg_dry = bg_sat / (1.0 + 300.0 * rv)
    mug_sat = 0.013 + 4e-5 * p
    with open(d / "pvtg.csv", "w") as f:
        f.write("p,rv_sat,bg_sat,mug_sat,rv_dry,bg_dry,mug_dry\n")
        for row in zip(p, rv, bg_sat, mug_sat, 0 * p, bg_dry, 0.97 * mug_sat):
            f.write(",".join("%.8g" % v for v in row) + "\n")
    with open(d / "pvto.csv", "w") as f:
        f.write("p,rs,bo,muo\n")
        for pp in p:
            f.write("%.8g,%.8g,%.8g,%.8g\n" % (pp, 2.0 + 0.45 * pp, 1.02 + 0.0012 * pp, 0.9 - 0.0012 * pp))


def pvt_cfg(d):
    return {"source": "tables", "oil_table": str(d / "pvto.csv"), "gas_table": str(d / "pvtg.csv"),
            "surface_density": {"oil": 780.0, "gas": 0.8, "water": 1013.0},
            "water": {"bw": 1.02, "cw": 4e-5, "muw": 0.35, "ref_pressure": 250.0}, "co": 1.5e-4}


def tank(d, p_init, rv=None, rate=3e4, sorg=0.3, run=True):
    """One cell of gas over connate water; the condensate stays put below Sorg, so depletion is a CVD."""
    initial = {"datum_depth": 2510, "datum_pressure": p_init, "owc": 2600, "goc": 2600}
    if rv is not None:
        initial["rv"] = rv
    cfg = {"units": "metric",
           "grid": {"nx": 1, "ny": 1, "nz": 1, "dx": 300, "dy": 300, "dz": 20, "top": 2500,
                    "porosity": 0.2, "permx": 100},
           "rock": {"compressibility": 0.0},
           "pvt": pvt_cfg(d),
           "relperm": {"swc": 0.2, "sorw": 0.2, "sorg": sorg, "sgc": 0.05, "krw_max": 0.4, "kro_max": 0.8,
                       "krg_max": 0.8, "nw": 2, "now": 2, "ng": 2, "nog": 2},
           "initial": initial,
           "wells": [{"name": "P", "type": "producer", "i": 1, "j": 1}],
           "simulation": {"dt_max": 20.0}}
    m = build_model(cfg)
    sim = m.simulator()
    if not run:
        return m, sim, None
    times = np.arange(50.0, 1501.0, 50.0)
    ctl = {"P": Control("grat", rate, 20.0)}
    return m, sim, sim.run([ReportStep(float(t), ctl) for t in times])


def test_tables_give_vaporized_oil(tmp_path):
    write_tables(tmp_path)
    m, sim, _ = tank(tmp_path, P_DEW, run=False)
    pvt = sim.pvt
    assert pvt.has_rv
    p = np.array([50.0, 150.0, 250.0])
    np.testing.assert_allclose(pvt.rv_sat(p), rv_sat(p), rtol=1e-6, atol=1e-12)
    # Bg of the saturated and of the dry gas at the table's points, linear in Rv between them
    b_sat, _ = pvt.gas(p)
    b_dry, _ = pvt.gas(p, 0.0 * p)
    b_half, _ = pvt.gas(p, 0.5 * pvt.rv_sat(p))
    np.testing.assert_allclose(b_half, 0.5 * (b_sat + b_dry), rtol=1e-12)
    assert np.all(b_dry > b_sat)


def test_saturated_gas_depletes_as_a_cvd(tmp_path):
    """Produced condensate-gas ratio is the cell's Rv_sat while the condensate is immobile; mass balances."""
    write_tables(tmp_path)
    m, sim, res = tank(tmp_path, P_DEW)
    assert m.init.sat.all() and not m.init.ug.any()
    w = res.wells["P"]
    p_cell = res.field["pressure_pv"]
    ogr = w["flowing_oil_rate"] / w["flowing_gas_rate"]
    pvt = sim.pvt
    np.testing.assert_allclose(ogr, pvt.rv_sat(p_cell), rtol=1e-6)
    # relative to the oil in place, which is about Rv (1e-4) of the gas: the Newton tolerances are on pore volume
    assert np.max(np.abs(res.field["mb_error_oil"])) < 1e-5
    assert np.max(np.abs(res.field["mb_error_gas"])) < 1e-6
    # condensate drops out below the dew point and stays in the reservoir
    so = res.field["oip"]
    assert so[-1] > 0 and res.field["oip_vap"][-1] < res.initial["oip_vap"]
    assert p_cell[-1] < 150.0


def test_undersaturated_gas_switches_at_its_own_dew_point(tmp_path):
    """A leaner gas (Rv 1e-4) above its dew point: constant OGR and no condensate until Rv_sat(p) = 1e-4."""
    write_tables(tmp_path)
    rv0 = 1e-4
    m, sim, res = tank(tmp_path, 380.0, rv=rv0)
    assert m.init.ug.all() and not m.init.sat.any()
    np.testing.assert_allclose(m.init.x, rv0)
    pvt = sim.pvt
    p_dew = 100.0 + (P_DEW - 100.0) * ((rv0 - 3e-5) / 1.2e-4) ** (2 / 3)
    p_cell = res.field["pressure_pv"]
    ogr = res.wells["P"]["flowing_oil_rate"] / res.wells["P"]["flowing_gas_rate"]
    above, below = p_cell > p_dew + 2.0, p_cell < p_dew - 2.0
    assert above.any() and below.any()
    np.testing.assert_allclose(ogr[above], rv0, rtol=1e-6)
    np.testing.assert_allclose(res.field["oip"][above], 0.0, atol=1e-6 * res.initial["oip_vap"])
    np.testing.assert_allclose(ogr[below], pvt.rv_sat(p_cell[below]), rtol=1e-6)
    assert np.all(res.field["oip"][below] > 0)
    assert np.max(np.abs(res.field["mb_error_oil"])) < 1e-5


def _states(sim, seed=5):
    """A state with all three hydrocarbon states: saturated, undersaturated oil, undersaturated gas."""
    rng = np.random.default_rng(seed)
    s = sim.state.copy()
    n = s.p.size
    s.p = 250.0 * (1.0 + 0.05 * rng.standard_normal(n))
    s.sw = 0.2 + 0.3 * rng.random(n)
    kind = np.arange(n) % 3
    s.sat, s.ug = kind == 0, kind == 2
    rs_sat, rv_s = sim.pvt.rs_sat(s.p), sim.pvt.rv_sat(s.p)
    s.x = np.where(kind == 0, np.minimum(0.05 + 0.3 * rng.random(n), 1.0 - s.sw - 0.02),
                   np.where(kind == 1, 0.8 * rs_sat, 0.7 * rv_s))
    return s


def test_jacobian_matches_finite_differences(tmp_path):
    write_tables(tmp_path)
    cfg = oil_config()
    cfg.update(units="metric", pvt=pvt_cfg(tmp_path))
    cfg["grid"] = dict(cfg["grid"], top=2500, dx=100, dy=100, dz=[12, 12])
    cfg["rock"] = {"compressibility": 5e-5, "ref_pressure": 250}
    cfg["relperm"] = dict(cfg["relperm"], pcow_max=0.3, pcog_max=0.1)
    cfg["initial"] = {"datum_depth": 2512, "datum_pressure": 250, "owc": 2520, "goc": 2505}
    m = build_model(cfg)
    sim = m.simulator()
    sim._set_controls({"P1": Control("lrat", 300.0, 50.0), "I1": Control("rate", 200.0, 600.0),
                       "G1": Control("bhp", 320.0)})
    m0 = sim.masses(sim.state.copy())[:3]
    s = _states(sim)
    s.bhp = np.array([s.p[w.cells].mean() + (-40.0 if w.is_producer else 40.0) for w in m.wells])
    head = GRAVITY * sim._well_density(s)
    dt = 5.0
    R, J, _ = sim.assemble(s, m0, dt, head)
    J = J.toarray()
    n = sim.n

    def resid(st):
        return sim.assemble(st, m0, dt, head, need_jac=False)[0]

    Jfd = np.zeros_like(J)
    for j in range(sim.N):
        sp, sm = s.copy(), s.copy()
        if j < 3 * n:
            cell, var = divmod(j, 3)
            arr = ("p", "sw", "x")[var]
            v = getattr(s, arr)[cell]
            h = 1e-6 * max(abs(v), 1e-2) if arr != "x" or not s.ug[cell] else 1e-4 * abs(v)
            getattr(sp, arr)[cell] += h
            getattr(sm, arr)[cell] -= h
        else:
            k = j - 3 * n
            h = 1e-6 * max(abs(s.bhp[k]), 1.0)
            sp.bhp[k] += h
            sm.bhp[k] -= h
        Jfd[:, j] = (resid(sp) - resid(sm)) / (2 * h)
    for k in range(sim.nw):
        if sim.c_rate[k] and sim.c_open[k]:
            J[3 * n + k, 3 * n + k] -= -1e-6 * max(abs(sim.c_target[k]), 1.0)
    scale = np.maximum(np.abs(J).max(axis=1, keepdims=True), 1e-12)
    err = np.abs(J - Jfd) / scale
    assert err.max() < 1e-5, "max relative Jacobian error %.3e" % err.max()


def test_vaporized_oil_can_be_switched_off(tmp_path):
    write_tables(tmp_path)
    cfg = pvt_cfg(tmp_path)
    cfg["vaporized_oil"] = False
    from resim.pvt import build_pvt
    from resim.units import Units
    pvt = build_pvt(cfg, Units("metric"), 300.0)
    assert not pvt.has_rv
    with pytest.raises(AttributeError):
        pvt.gas_rv
