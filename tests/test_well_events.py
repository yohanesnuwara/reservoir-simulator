"""Well events: a completion given 'shut: date' closes from that date on (a water shut-off)."""
import numpy as np

from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control
from test_active_cells import gas_cfg


def cfg(shut=None):
    c = gas_cfg(2, 0.9)
    c["start_date"] = "2020-01-01"
    c["grid"]["regions"] = {"boxes": [{"name": "a", "i": [1, 1]}, {"name": "b", "i": [2, 2]}], "trans": {"a-b": 0.0}}
    comp = [{"i": 1, "j": 1, "k": 1}, {"i": 2, "j": 1, "k": 1}]
    if shut:
        comp[1]["shut"] = shut
    c["wells"] = [{"name": "G", "type": "producer", "completions": comp}]
    return c


def run(c):
    m = build_model(c)
    sim = m.simulator()
    steps = [ReportStep(float(t), {"G": Control("bhp", 150.0)}) for t in (30, 61, 91, 122)]
    return m, sim, sim.run(steps)


def test_shut_completion_stops_flowing_from_its_date():
    m0, s0, r0 = run(cfg())
    m1, s1, r1 = run(cfg("2020-03-01"))         # day 60: from the report step that starts at 61
    assert np.isinf(m1.wells[0].shut_t[0]) and m1.wells[0].shut_t[1] == 60
    g0, g1 = np.asarray(r0.wells["G"]["gas_rate"]), np.asarray(r1.wells["G"]["gas_rate"])
    np.testing.assert_allclose(g1[:2], g0[:2], rtol=1e-12)    # both open up to day 61
    assert np.all(g1[2:] < 0.75 * g0[2:])                     # one of two (sealed) cells left after
    assert s1.pwi[1] == 0.0 and s1.pwi[0] == s1.pwi_all[0]
    p_shut = s1.state.p[1]                                    # the closed cell keeps its pressure
    _, s2, _ = run(cfg("2020-03-01"))
    assert abs(p_shut - s2.state.p[1]) < 1e-9
    assert np.max(np.abs(r1.field["mb_error_gas"])) < 2 * np.max(np.abs(r0.field["mb_error_gas"])) + 1e-9


def test_shut_needs_a_start_date():
    c = cfg("2020-03-01")
    del c["start_date"]
    try:
        build_model(c)
    except ValueError as e:
        assert "start_date" in str(e)
    else:
        raise AssertionError("no error")


def test_shut_fraction_keeps_the_open_share():
    c = cfg("2020-03-01")
    c["wells"][0]["completions"][1]["shut_fraction"] = 0.4
    m, sim, _ = run(c)
    assert m.wells[0].shut_keep[1] == 0.6
    np.testing.assert_allclose(sim.pwi[1], 0.6 * sim.pwi_all[1], rtol=1e-12)
