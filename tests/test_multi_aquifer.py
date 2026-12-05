"""A list of aquifers (one per region): the same as one aquifer when there is one, and each aquifer feeds and
depletes on its own."""
import copy

import numpy as np

from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control
from test_active_cells import gas_cfg


def base():
    c = gas_cfg(4, 0.9)
    c["grid"].update(ny=3, nz=2, dz=10)
    c["initial"].update(owc=2015, goc=2015)                    # water in the lower layer
    c["relperm"].update(sorg=0.1)
    c["wells"] = [{"name": "G", "type": "producer", "completions": [[1, 2, 1], [4, 2, 1]]}]
    return c


def run(c):
    m = build_model(c)
    sim = m.simulator()
    r = sim.run([ReportStep(float(t), {"G": Control("grat", 2e5, 20.0)}) for t in range(60, 721, 60)])
    return sim, r


AQ = {"type": "fetkovich", "location": "y+", "pore_volume": 5e7, "productivity_index": 200, "compressibility": 1e-4}


def test_a_list_of_one_is_one_aquifer():
    c1, c2 = base(), base()
    c1["aquifer"] = dict(AQ)
    c2["aquifer"] = [dict(AQ, name="all")]
    s1, r1 = run(c1)
    s2, r2 = run(c2)
    np.testing.assert_allclose(r2.field["aquifer_influx"], r1.field["aquifer_influx"], rtol=1e-10)
    np.testing.assert_allclose(r2.wells["G"]["water_rate"], r1.wells["G"]["water_rate"], rtol=1e-10, atol=1e-12)


def test_split_aquifers_add_up_and_act_apart():
    whole, split, half = base(), base(), base()
    whole["aquifer"] = dict(AQ)
    split["aquifer"] = [dict(AQ, name="a", i=[1, 2], pore_volume=2.5e7, productivity_index=100),
                        dict(AQ, name="b", i=[3, 4], pore_volume=2.5e7, productivity_index=100)]
    half["aquifer"] = [dict(AQ, name="a", i=[1, 2], pore_volume=2.5e7, productivity_index=100),
                       dict(AQ, name="b", i=[3, 4], pore_volume=2.5e5, productivity_index=1)]
    sw, rw = run(whole)
    ss, rs = run(split)
    sh, rh = run(half)
    aq = ss.aquifer
    assert aq.names == ["a", "b"] and aq.cells.size == sw.aquifer.cells.size
    # symmetric split of a symmetric case: about the same influx as one aquifer
    np.testing.assert_allclose(rs.field["aquifer_influx"][-1], rw.field["aquifer_influx"][-1], rtol=0.1)
    # a weak second aquifer: less water in, and each aquifer keeps its own pressure
    assert rh.field["aquifer_influx"][-1] < 0.8 * rs.field["aquifer_influx"][-1]
    a, b = sh.aquifer.aquifers
    assert a.We > 10 * b.We
    assert np.max(np.abs(rh.field["mb_error_gas"])) < 1e-6
