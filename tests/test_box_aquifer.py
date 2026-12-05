"""A local aquifer on a box of cells (location: box), and per-well history errors."""
import copy

import numpy as np
import pytest

from resim.model import build_model
from test_multi_aquifer import AQ, base, run


def test_box_aquifer_feeds_only_its_cells():
    c = base()
    c["aquifer"] = [dict(AQ, name="local", location="box", i=[1, 1], j=[2, 2], k=[1, 1])]
    s, r = run(c)
    aq = s.aquifer.aquifers[0]
    g = build_model(c).grid
    assert aq.cells.size == 1
    assert (g.i[aq.cells[0]], g.j[aq.cells[0]], g.k[aq.cells[0]]) == (0, 1, 0)
    assert r.field["aquifer_influx"][-1] > 0
    # the well's cell is fed directly: more water than with no aquifer
    c0 = base()
    c0["aquifer"] = None
    _, r0 = run(c0)
    assert np.sum(r.wells["G"]["water_rate"]) > np.sum(r0.wells["G"]["water_rate"])


def test_box_aquifer_needs_i_j_k():
    c = base()
    c["aquifer"] = [dict(AQ, name="bad", location="box", i=[1, 1], j=[2, 2])]
    with pytest.raises(ValueError, match="box"):
        build_model(c).simulator()


def test_per_well_error():
    import pandas as pd
    from resim.history import HistoryData, build_observations
    from test_active_cells import gas_cfg
    cfg = gas_cfg(3, 0.9)
    m = build_model(cfg)
    t = np.array([30.0, 60.0])
    start = pd.Timestamp("2020-01-01")
    w = np.array([100.0, 200.0])
    hist = HistoryData(start=start, dates=[start + pd.Timedelta(days=x) for x in t], t=t, wells=["G"],
                       data={("G", "gas_rate"): np.ones(2), ("G", "oil_rate"): np.zeros(2),
                             ("G", "water_rate"): w, ("G", "bhp"): np.full(2, 200.0)},
                       present={"G": np.ones(2, bool)})
    h = {"match": ["water_rate"], "errors": {"water_rate": {"rel": 0.1, "abs": 1.0}}}
    o = build_observations(m, hist, h)
    np.testing.assert_allclose(o.sigma, 0.1 * w)
    h["errors"]["water_rate"]["wells"] = {"G": {"rel": 0.02}}
    o2 = build_observations(m, hist, copy.deepcopy(h))
    np.testing.assert_allclose(o2.sigma, 0.02 * w)
    h["errors"]["water_rate"]["wells"] = {"X": {"rel": 0.02}}
    with pytest.raises(ValueError, match="unknown well"):
        build_observations(m, hist, h)
