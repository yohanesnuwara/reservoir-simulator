"""PVT regions (pvt.regions, like PVTNUM): each cell takes its own region's tables and surface densities, and the
equilibration gives each region its own fluid."""
import copy

import numpy as np

from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control
from test_vaporized_oil import P_DEW, pvt_cfg, write_tables


def write_lean(src, dst):
    """the same gas holding half the condensate"""
    dst.mkdir()
    rows = open(src / "pvtg.csv").read().splitlines()
    out = [rows[0]]
    for r in rows[1:]:
        v = [float(x) for x in r.split(",")]
        v[1] *= 0.5
        out.append(",".join("%.8g" % x for x in v))
    (dst / "pvtg.csv").write_text("\n".join(out) + "\n")
    (dst / "pvto.csv").write_text((src / "pvto.csv").read_text())


def two_tanks(d, regions=None, seal=True):
    """two cells side by side, a well in each; sealed from each other so each is its own tank"""
    pvt = pvt_cfg(d)
    if regions is not None:
        pvt["regions"] = regions
    grid = {"nx": 2, "ny": 1, "nz": 1, "dx": 300, "dy": 300, "dz": 20, "top": 2500, "porosity": 0.2, "permx": 100}
    if seal:
        grid["regions"] = {"boxes": [{"name": "a", "i": [1, 1]}, {"name": "b", "i": [2, 2]}], "trans": {"a-b": 0.0}}
    return {"units": "metric", "grid": grid, "rock": {"compressibility": 0.0}, "pvt": pvt,
            "relperm": {"swc": 0.2, "sorw": 0.2, "sorg": 0.3, "sgc": 0.05, "krw_max": 0.4, "kro_max": 0.8,
                        "krg_max": 0.8, "nw": 2, "now": 2, "ng": 2, "nog": 2},
            "initial": {"datum_depth": 2510, "datum_pressure": P_DEW - 20.0, "owc": 2600, "goc": 2600},
            "wells": [{"name": "A", "type": "producer", "i": 1, "j": 1}, {"name": "B", "type": "producer", "i": 2, "j": 1}],
            "simulation": {"dt_max": 20.0}}


def run(cfg):
    m = build_model(cfg)
    sim = m.simulator()
    ctl = {"A": Control("grat", 2e4, 20.0), "B": Control("grat", 2e4, 20.0)}
    return m, sim.run([ReportStep(float(t), ctl) for t in np.arange(50.0, 1001.0, 50.0)])


def test_one_region_with_the_same_tables_changes_nothing(tmp_path):
    write_tables(tmp_path)
    same = {"name": "b", "i": [2, 2], "oil_table": str(tmp_path / "pvto.csv"), "gas_table": str(tmp_path / "pvtg.csv")}
    m0, r0 = run(two_tanks(tmp_path))
    m1, r1 = run(two_tanks(tmp_path, [same]))
    assert list(m1.pvt.region) == [0, 1]
    for w in ("A", "B"):
        np.testing.assert_allclose(r1.wells[w]["flowing_oil_rate"], r0.wells[w]["flowing_oil_rate"], rtol=1e-10)
    np.testing.assert_allclose(m1.init.p, m0.init.p, rtol=1e-12)


def test_each_cell_takes_its_regions_fluid(tmp_path):
    write_tables(tmp_path)
    write_lean(tmp_path, tmp_path / "lean")
    lean = {"name": "b", "i": [2, 2], "gas_table": str(tmp_path / "lean" / "pvtg.csv"),
            "surface_density": {"oil": 760.0, "gas": 0.75}}
    m, r = run(two_tanks(tmp_path, [lean]))
    pvt = m.pvt
    assert pvt.names == ["default", "b"]
    np.testing.assert_allclose(pvt.rho_o_sc, [780.0, 760.0])
    np.testing.assert_allclose(pvt.rho_g_sc, [0.8, 0.75])
    np.testing.assert_allclose(pvt.rho_w_sc, [1013.0, 1013.0])
    # initial gas saturated with its own region's condensate
    rv0 = [t.rv_sat(np.array([m.init.p[c]]))[0] for c, t in enumerate(pvt.tables)]
    np.testing.assert_allclose(m.init.rv, rv0, rtol=1e-9)
    np.testing.assert_allclose(m.init.rv[1] / m.init.rv[0], 0.5, rtol=0.02)
    # sealed tanks: each well's production is that of a one-region model with its region's fluid
    rich = copy.deepcopy(two_tanks(tmp_path))
    all_lean = two_tanks(tmp_path)
    all_lean["pvt"]["gas_table"] = lean["gas_table"]
    all_lean["pvt"]["surface_density"].update(oil=760.0, gas=0.75)
    _, ra = run(rich)
    _, rb = run(all_lean)
    for w, ref in (("A", ra), ("B", rb)):
        np.testing.assert_allclose(r.wells[w]["flowing_oil_rate"], ref.wells[w]["flowing_oil_rate"], rtol=1e-6)
        np.testing.assert_allclose(r.wells[w]["bhp"], ref.wells[w]["bhp"], rtol=1e-6)
    ogr_a = r.wells["A"]["flowing_oil_rate"][0] / r.wells["A"]["flowing_gas_rate"][0]
    ogr_b = r.wells["B"]["flowing_oil_rate"][0] / r.wells["B"]["flowing_gas_rate"][0]
    assert 0.45 < ogr_b / ogr_a < 0.55
    assert np.max(np.abs(r.field["mb_error_oil"])) < 1e-5


def test_open_regions_mix_and_conserve_mass(tmp_path):
    write_tables(tmp_path)
    write_lean(tmp_path, tmp_path / "lean")
    lean = {"name": "b", "i": [2, 2], "gas_table": str(tmp_path / "lean" / "pvtg.csv")}
    cfg = two_tanks(tmp_path, [lean], seal=False)
    cfg["wells"] = cfg["wells"][:1]
    m = build_model(cfg)
    sim = m.simulator()
    r = sim.run([ReportStep(float(t), {"A": Control("grat", 2e4, 20.0)}) for t in np.arange(50.0, 1001.0, 50.0)])
    assert np.max(np.abs(r.field["mb_error_oil"])) < 1e-5
