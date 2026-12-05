"""initial.swatinit (like ECLIPSE SWATINIT): the given Sw above the contact, Pcow scaled per cell so the column is in
capillary-gravity equilibrium: with no well flowing, nothing moves."""
import numpy as np

from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control
from test_active_cells import gas_cfg


def column(swat):
    cfg = gas_cfg(1, 0.9)
    cfg["grid"].update(nz=12, dz=4, top=1990, kv_kh=0.5)
    cfg["initial"].update(datum_depth=2000, datum_pressure=250, owc=2030, goc=2030, swatinit=swat)
    cfg["relperm"].update(swc=0.2, pcow_max=0.0, pcow_exp=2.0)
    cfg["wells"][0]["k"] = 1
    return cfg


def test_swatinit_sets_sw_above_the_contact_and_stays_put():
    target = np.linspace(0.25, 0.7, 12).tolist()          # one value per layer (nx * ny = 1, so per cell)
    m = build_model(column(target))
    g, s0 = m.grid, m.init
    above = g.depth + 0.5 * g.dz < 2030 - 1e-9
    assert np.allclose(s0.sw[above], np.asarray(target)[above], atol=1e-9)
    assert np.all(s0.sw[g.depth > 2030] > 0.999)
    assert np.ndim(m.relperm.pcow_max) == 1 and np.all(m.relperm.pcow_max[above] > 0)
    sim = m.simulator()
    res = sim.run([ReportStep(t_end=200.0, controls={"G": Control(open=False)})])
    assert np.max(np.abs(sim.state.sw - s0.sw)) < 1e-6
    assert np.max(np.abs(sim.state.p - s0.p)) < 1e-6


def test_swatinit_below_swc_keeps_swc():
    m = build_model(column(0.1))
    above = m.grid.depth + 0.5 * m.grid.dz < 2030
    assert np.allclose(m.init.sw[above], 0.2)


def test_swatinit_boxes_set_or_raise_sw():
    swat = {"value": [0.3] * 6 + [0.7] * 6,
            "boxes": [{"name": "wet", "k": [3, 8], "min": 0.6}, {"name": "dry_top", "k": [1, 1], "value": 0.25}]}
    m = build_model(column(swat))
    g, sw = m.grid, m.init.sw
    above = g.depth + 0.5 * g.dz < 2030 - 1e-9
    expect = np.array([0.25, 0.3, 0.6, 0.6, 0.6, 0.6, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])   # min keeps the wetter 0.7
    assert np.allclose(sw[above], expect[g.k[above]], atol=1e-9)
    import pytest
    with pytest.raises(ValueError):
        build_model(column({"value": 0.3, "boxes": [{"name": "x", "k": [1, 1], "value": 0.5, "min": 0.4}]}))
