"""Water vapour in the produced gas (wells: vapour_wgr) and formation-test pressures as observations
(history.pressure_points)."""
import copy

import numpy as np
import pandas as pd
import pytest

from resim.history import HistoryData, build_observations
from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control
from test_multi_aquifer import base, run


def test_vapour_wgr_adds_water_in_proportion_to_gas_and_leaves_the_flow_alone():
    c0 = base()
    c1 = copy.deepcopy(c0)
    c1["wells"][0]["vapour_wgr"] = 3e-6                       # Sm3 water per Sm3 gas
    _, r0 = run(c0)
    _, r1 = run(c1)
    g0, g1 = r0.wells["G"], r1.wells["G"]
    np.testing.assert_allclose(g1["gas_rate"], g0["gas_rate"])          # the reservoir run is unchanged
    np.testing.assert_allclose(g1["bhp"], g0["bhp"])
    np.testing.assert_allclose(g1["water_rate"] - g0["water_rate"], 3e-6 * g1["gas_rate"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(g1["cum_water"] - g0["cum_water"], 3e-6 * g1["cum_gas"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(r1.field["water_rate"] - r0.field["water_rate"], 3e-6 * r1.field["gas_rate"],
                               rtol=1e-9, atol=1e-12)


def test_vapour_wgr_must_not_be_negative():
    c = base()
    c["wells"][0]["vapour_wgr"] = -1.0
    with pytest.raises(ValueError, match="vapour_wgr"):
        build_model(c)


def _hist(t):
    start = pd.Timestamp("2020-01-01")
    n = len(t)
    return HistoryData(start=start, dates=[start + pd.Timedelta(days=float(x)) for x in t], t=np.asarray(t, float),
                       wells=["G"], data={("G", "gas_rate"): np.full(n, 2e5), ("G", "oil_rate"): np.zeros(n),
                                          ("G", "water_rate"): np.zeros(n), ("G", "bhp"): np.full(n, 200.0)},
                       present={"G": np.ones(n, bool)})


def test_pressure_points_record_their_cells_and_are_scored():
    c = base()
    t = list(range(60, 721, 60))
    c["history"] = {"match": ["bhp"], "pressure_points": [
        {"name": "P1", "date": "2020-04-15", "i": 2, "j": 2, "k": 1, "pressure": 240.0, "sigma": 2.0},
        {"name": "D1", "date": "2021-06-01", "i": 4, "j": 3, "k": 2, "depletion": 10.0, "sigma": 1.5}]}
    m = build_model(c)
    sim = m.simulator()
    assert len(sim.opts.probe_cells) == 2
    r = sim.run([ReportStep(float(x), {"G": Control("grat", 2e5, 20.0)}) for x in t])
    assert r.probe0.shape == (2,) and len(r.probes) == len(t)
    # the probe is the cell's pressure at the end of each report step
    c2 = copy.deepcopy(c)
    sim2 = build_model(c2).simulator(store_maps=True)
    r2 = sim2.run([ReportStep(float(x), {"G": Control("grat", 2e5, 20.0)}) for x in t])
    cell = sim2.opts.probe_cells[0]
    np.testing.assert_allclose([p[0] for p in r2.probes], [mp["p"][cell] for mp in r2.maps[1:]])
    hist = _hist(t)
    o = build_observations(m, hist, c["history"])
    pts = [n for n, q in enumerate(o.quantity) if q in ("pressure_point", "depletion_point")]
    assert [o.well[n] for n in pts] == ["P1", "D1"]
    assert [o.quantity[n] for n in pts] == ["pressure_point", "depletion_point"]
    # the period whose end is the first on or after the date: 2020-04-15 is day 105 -> period ending day 120
    assert o.period[pts[0]] == 1 and o.period[pts[1]] == 8          # 2021-06-01 is day 517 -> day 540
    np.testing.assert_allclose(o.sigma[pts], [2.0, 1.5])                 # no inflation on single measurements
    d = o.extract(r.wells, r)
    assert d[pts[0]] == pytest.approx(r.probes[1][0])
    assert d[pts[1]] == pytest.approx(r.probe0[1] - r.probes[8][1])
    assert d[pts[1]] > 0                                                 # the field depletes


def test_pressure_point_errors():
    c = base()
    c["history"] = {"pressure_points": [{"name": "X", "date": "2020-02-01", "i": 9, "j": 1, "k": 1, "pressure": 1}]}
    with pytest.raises(ValueError, match="outside the grid"):
        build_model(c).simulator()
    c["history"]["pressure_points"] = [{"name": "X", "date": "2020-02-01", "i": 1, "j": 1, "k": 1}]
    with pytest.raises(ValueError, match="one of pressure or depletion"):
        build_model(c).simulator()
    c["history"]["pressure_points"] = [{"name": "X", "date": "2020-02-01", "i": 1, "j": 1}]
    with pytest.raises(ValueError, match="needs i, j and k"):
        build_model(c).simulator()
