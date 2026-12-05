"""The per-well inflow (Simulator.well_inflow) and its export for engineering_toolbox (export.py)."""
import json

import numpy as np

from conftest import oil_config
from resim.export import COLUMNS, well_inflow_table
from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control


def _run(months=12):
    cfg = oil_config()
    cfg["wells"] = [w for w in cfg["wells"] if w["name"] == "P1"]
    m = build_model(cfg)
    sim = m.simulator()
    u = m.units

    def controls(k):  # shut for the last month: zero rates there
        return {"P1": Control("orat", u.to_internal(0.0 if k == months else 300.0, "oil_rate"),
                              u.to_internal(800, "pressure"))}
    steps = [ReportStep(t_end=30.4375 * k, controls=controls(k)) for k in range(1, months + 1)]
    return m, sim, sim.run(steps)


def test_inflow_is_linear_in_the_drawdown():
    """q_res = J (p_wb - bhp) at every open step; the flowing rates are those of the rate the well is held at."""
    m, sim, res = _run()
    d = {k: np.asarray(v, float) for k, v in res.wells["P1"].items()}
    is_open = np.asarray(res.wells["P1"]["open"], bool)
    q = d["productivity_index"] * (d["well_block_pressure"] - d["bhp"])
    assert np.all(d["productivity_index"] > 0)
    assert np.allclose(d["reservoir_rate"][is_open], q[is_open], rtol=1e-6)
    # held at 300 STB/d of oil: the end-of-step oil rate is the target, as is the step average
    target = m.units.to_internal(300.0, "oil_rate")
    assert np.allclose(d["flowing_oil_rate"][is_open], target, rtol=1e-4)
    assert np.allclose(d["oil_rate"][is_open], target, rtol=1e-4)
    # the shut month: no flow, but the well block pressure and index are still given
    assert not is_open[-1] and d["reservoir_rate"][-1] == 0.0 and d["flowing_oil_rate"][-1] == 0.0
    assert np.isfinite(d["well_block_pressure"][-1])


def test_well_inflow_table():
    m, sim, res = _run(3)
    doc = json.loads(json.dumps(well_inflow_table(res, m, "2030-01-01", "test")))  # JSON-clean
    assert set(doc) >= {"title", "source", "columns", "rows"}
    assert [r["well"] for r in doc["rows"]] == ["P1"] * 3  # producers only
    for row in doc["rows"]:
        assert set(row) <= set(COLUMNS)
    assert doc["rows"][0]["date"] == "2030-01-31" and abs(doc["rows"][0]["duration"] - 30.4375) < 1e-9
    assert doc["rows"][-1]["bottomhole_pressure"] is None  # shut in the last step
    assert abs(doc["rows"][0]["temperature"] - (180 - 32) / 1.8) < 1e-9
