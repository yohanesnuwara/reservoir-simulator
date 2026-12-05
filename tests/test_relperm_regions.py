"""relperm.regions (like SATNUM for the water curve): krw_max, nw, Swcr per box of cells."""
import numpy as np
import pytest

from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control
from test_active_cells import gas_cfg


def cfg(regions=None):
    c = gas_cfg(2, 0.9)
    c["grid"].update(nz=2, dz=10)
    c["relperm"].update(krw_max=0.1, nw=3.0)
    c["initial"].update(owc=2012.0, goc=2012.0)       # the lower layer is wet, its water mobile
    if regions is not None:
        c["relperm"]["regions"] = regions
    c["wells"] = [{"name": "G", "type": "producer", "completions": [{"i": 1, "j": 1, "k": 1}, {"i": 1, "j": 1, "k": 2}]}]
    return c


def water(c):
    m = build_model(c)
    sim = m.simulator()
    res = sim.run([ReportStep(float(t), {"G": Control("bhp", 150.0)}) for t in (30, 60, 90)])
    return m, res


def test_region_values_per_cell():
    m, _ = water(cfg([{"name": "west", "i": [1, 1], "krw_max": 0.8, "nw": 2.0},
                      {"name": "west_low", "i": [1, 1], "k": [2, 2], "swcr": 0.3}]))
    rp, g = m.relperm, m.grid
    west = g.i == 0
    np.testing.assert_allclose(rp.krw_max[west & (g.k == 0)], 0.8)      # region 1
    np.testing.assert_allclose(rp.krw_max[west & (g.k == 1)], 0.1)      # region 2 overrides: only Swcr given
    np.testing.assert_allclose(rp.swcr[west & (g.k == 1)], 0.3)
    np.testing.assert_allclose(rp.krw_max[~west], 0.1)
    np.testing.assert_allclose(rp.nw[~west], 3.0)
    assert rp.region_names == ["rest", "west", "west_low"]
    sw = np.full(g.n, 0.6)
    expect = np.where(west & (g.k == 0), 0.8 * ((0.6 - 0.2) / 0.6) ** 2, 0.1 * ((0.6 - 0.2) / 0.6) ** 3)
    expect = np.where(west & (g.k == 1), 0.1 * ((0.6 - 0.3) / 0.5) ** 3, expect)
    np.testing.assert_allclose(rp.krw(sw), expect)
    np.testing.assert_allclose(rp.base.krw(np.array([0.6])), 0.1 * ((0.6 - 0.2) / 0.6) ** 3)


def test_regions_change_the_water_produced():
    q = lambda r: np.asarray(r.wells["G"]["water_rate"])
    _, r0 = water(cfg())
    _, r1 = water(cfg([{"name": "same", "i": [1, 2], "krw_max": 0.1}]))
    _, r2 = water(cfg([{"name": "west", "i": [1, 1], "krw_max": 0.9, "nw": 1.5}]))
    np.testing.assert_allclose(q(r1), q(r0), rtol=1e-10)
    # the small tank's mobile water comes out early: more of it, sooner, where the water flows more easily
    assert q(r0)[0] > 0 and q(r2)[0] > 2.0 * q(r0)[0]
    cw = lambda r: np.asarray(r.wells["G"]["cum_water"])[-1]
    assert cw(r2) > 2.0 * cw(r0)


def test_region_errors():
    with pytest.raises(ValueError):
        build_model(cfg([{"name": "x", "i": [1, 1], "sorw": 0.3}]))
