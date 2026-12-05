"""Equilibration regions (initial.regions, like EQLNUM): a box overrides the initial section's settings, e.g. a
deeper contact; with the datum in the gas, the gas pressure is one column and only the water differs."""
import numpy as np

from resim.model import build_model
from test_vaporized_oil import P_DEW, pvt_cfg, write_tables


def columns(d, regions=None):
    grid = {"nx": 2, "ny": 1, "nz": 20, "dx": 300, "dy": 300, "dz": 2, "top": 2500, "porosity": 0.2, "permx": 100}
    init = {"datum_depth": 2505, "datum_pressure": P_DEW - 20.0, "owc": 2520, "goc": 2520}
    if regions is not None:
        init["regions"] = regions
    return {"units": "metric", "grid": grid, "rock": {"compressibility": 0.0}, "pvt": pvt_cfg(d),
            "relperm": {"swc": 0.2, "sorw": 0.2, "sorg": 0.3, "sgc": 0.05, "krw_max": 0.4, "kro_max": 0.8,
                        "krg_max": 0.8, "nw": 2, "now": 2, "ng": 2, "nog": 2},
            "initial": init, "wells": [{"name": "A", "type": "producer", "i": 1, "j": 1}]}


def test_a_region_with_the_same_settings_changes_nothing(tmp_path):
    write_tables(tmp_path)
    m0 = build_model(columns(tmp_path))
    m1 = build_model(columns(tmp_path, [{"name": "b", "i": [2, 2], "owc": 2520}]))
    for f in ("p", "sw", "sg", "rv"):
        np.testing.assert_allclose(getattr(m1.init, f), getattr(m0.init, f), rtol=1e-12, atol=1e-14)


def test_a_deeper_contact_in_one_region(tmp_path):
    write_tables(tmp_path)
    m = build_model(columns(tmp_path, [{"name": "b", "i": [2, 2], "owc": 2530, "goc": 2530}]))
    g, ini = m.grid, m.init
    a, b = g.i == 0, g.i == 1
    z = g.depth
    # water below each column's own contact, gas above
    assert np.all(ini.sg[a & (z > 2521)] == 0) and np.all(ini.sg[a & (z < 2519)] > 0.5)
    assert np.all(ini.sg[b & (z > 2531)] == 0) and np.all(ini.sg[b & (z < 2529)] > 0.5)
    # one gas column: equal pressures where both hold gas
    both_gas = (z < 2519)
    np.testing.assert_allclose(ini.p[a & both_gas], ini.p[b & both_gas], rtol=1e-10)
    # below both contacts the water is lighter-pressured in the deeper-contact column by about
    # (rho_w - rho_g) g dh over the 10 m
    deep = z > 2531
    dp = float(np.mean(ini.p[a & deep] - ini.p[b & deep]))
    assert 0.3 < dp < 1.0, dp
