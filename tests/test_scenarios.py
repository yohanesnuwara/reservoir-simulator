"""Regression tests: full runs with gas cap, aquifer, water and gas injection must
converge and conserve mass."""
import numpy as np

from conftest import oil_config
from resim.diagnostics import drive_indices
from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control


def _run(cfg, months, controls):
    m = build_model(cfg)
    sim = m.simulator()
    steps = [ReportStep(t_end=30.4375 * k, controls=controls(m, k)) for k in range(1, months + 1)]
    return m, sim.run(steps)


def test_gas_cap_aquifer_and_injection_conserve_mass():
    def controls(m, k):
        u = m.units
        return {"P1": Control("orat", u.to_internal(400, "oil_rate"), u.to_internal(800, "pressure")),
                "I1": Control("rate", u.to_internal(300 if k > 6 else 0, "water_rate"), u.to_internal(6000, "pressure")),
                # high-injectivity gas injection needs < 1 bar over-pressure (regression for a BHP clamp bug)
                "G1": Control("rate", u.to_internal(150 if k > 3 else 0, "gas_rate"), u.to_internal(6000, "pressure"))}
    m, res = _run(oil_config(), 24, controls)
    f = res.field
    assert np.max(np.abs(f["mb_error_oil"])) < 1e-5
    assert np.max(np.abs(f["mb_error_gas"])) < 1e-5
    assert f["gas_inj"][-1] > 0 and f["water_inj"][-1] > 0
    d = drive_indices(m, res, "oil")
    assert abs(d["closure"][-1]) < 0.05          # tank material balance agrees with the simulator


def test_rate_limited_by_bhp_switches_control():
    """A producer asked for more than it can deliver must switch to its BHP limit."""
    def controls(m, k):
        u = m.units
        return {"P1": Control("lrat", u.to_internal(1e5, "liquid_rate"), u.to_internal(2500, "pressure"))}
    cfg = oil_config()
    cfg["wells"] = [w for w in cfg["wells"] if w["name"] == "P1"]
    m, res = _run(cfg, 6, controls)
    bhp = m.units.from_internal(res.wells["P1"]["bhp"], "pressure")
    assert np.allclose(bhp, 2500.0, atol=1e-3)
    assert np.all(res.wells["P1"]["oil_rate"] + res.wells["P1"]["water_rate"] < m.units.to_internal(1e5, "liquid_rate"))


def test_trickle_rate_on_a_high_productivity_gas_well():
    """A monthly allocation of a few Sm3/d on a strong gas well needs a draw-down far under a millibar; the BHP
    guard that keeps a rate well flowing must not hold the BHP away from it (it used to stop Newton converging)."""
    cfg = {"units": "metric",
           "grid": {"nx": 5, "ny": 5, "nz": 1, "dx": 300, "dy": 300, "dz": 30, "top": 2000,
                    "porosity": 0.25, "permx": 2000},
           "rock": {"compressibility": 0.0},
           "pvt": {"source": "correlations", "api": 40, "gas_gravity": 0.65, "temperature": 90, "pb": 50},
           "relperm": {"swc": 0.2, "sorw": 0.2, "sorg": 0.1, "sgc": 0.05, "krw_max": 0.5, "kro_max": 1.0,
                       "krg_max": 0.9, "nw": 2.0, "now": 2.0, "ng": 2.0, "nog": 2.0},
           "initial": {"datum_depth": 2015, "datum_pressure": 250, "owc": 2500, "goc": 2500},
           "wells": [{"name": "G", "type": "producer", "i": 3, "j": 3}]}
    m = build_model(cfg)
    sim = m.simulator()
    rates = [2.0e6, 0.8, 1.1, 2.0e6]               # Sm3/d: flowing, two near-shut months, flowing again
    steps = [ReportStep(t_end=30.0 * (k + 1), controls={"G": Control("grat", q, 20.0)}) for k, q in enumerate(rates)]
    res = sim.run(steps)
    assert np.allclose(res.wells["G"]["gas_rate"], rates, rtol=1e-4)
    assert res.stats["time_step_cuts"] == 0


def test_aquifer_backflow_cannot_drain_residual_water():
    """With the aquifer pressure far below the reservoir, water may leave the aquifer cells only while it is mobile:
    at the residual water saturation nothing flows back, above it the outflow is the mobile share."""
    from resim.units import GRAVITY
    m = build_model(oil_config())
    sim = m.simulator()
    sim._set_controls({w.name: Control(open=False) for w in m.wells})
    aq = sim.aquifer
    aq.pa -= m.units.to_internal(300.0, "pressure")
    s = sim.state.copy()
    ac = aq.cells
    head = GRAVITY * sim._well_density(s)
    m0 = sim.masses(s)[:3]
    for sw, expect_flow in ((m.relperm.swc, False), (0.7, True)):
        s.sw[ac] = sw
        _, _, info = sim.assemble(s, m0, 1.0, head)
        q = info["aq_res"]
        assert np.all(q <= 0.0)
        assert (np.abs(q).max() > 0) == expect_flow
        unscaled = aq.influx_res(s.p[ac], 1.0)
        assert np.all(np.abs(q) <= np.abs(unscaled) + 1e-12)


def test_step_limit_stops_a_run():
    import pytest
    from resim.simulator import SimulationError
    cfg = oil_config()
    cfg["simulation"] = {"max_steps": 5, "dt_max": 5}
    def controls(m, k):
        return {"P1": Control("orat", m.units.to_internal(400, "oil_rate"), m.units.to_internal(800, "pressure"))}
    with pytest.raises(SimulationError, match="max_steps"):
        _run(cfg, 3, controls)
