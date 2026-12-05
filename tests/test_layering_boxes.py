"""grid.layer_fractions (zone-dependent layering per column) and grid.box_multipliers (MULTIPLY in a BOX)."""
import numpy as np
import pytest

from resim.grid import build_grid
from resim.units import Units


def cfg(**kw):
    c = {"nx": 2, "ny": 1, "nz": 3, "dx": 100, "dy": 100, "dz": 1, "top": 2000, "thickness": [[30.0, 20.0]],
         "porosity": 0.2, "permx": 100, "kv_kh": 0.1}
    c.update(kw)
    return c


def test_layer_fractions_per_column():
    # column 1: 1:1:2, column 2: 2:1:1 (not normalised on input)
    fr = [1, 2, 1, 1, 2, 1]                     # k=1: (1, 2), k=2: (1, 1), k=3: (2, 1); i fastest
    g = build_grid(cfg(layer_fractions=fr), Units("metric"))
    dz = g.dz.reshape(3, 1, 2)
    np.testing.assert_allclose(dz[:, 0, 0], [7.5, 7.5, 15.0])
    np.testing.assert_allclose(dz[:, 0, 1], [10.0, 5.0, 5.0])
    np.testing.assert_allclose(dz.sum(axis=0)[0], [30.0, 20.0])
    np.testing.assert_allclose(g.depth.reshape(3, 1, 2)[:, 0, 0], [2003.75, 2011.25, 2022.5])
    # a per-layer list behaves like dz proportions
    g2 = build_grid(cfg(layer_fractions=[1, 1, 2]), Units("metric"))
    np.testing.assert_allclose(g2.dz.reshape(3, 1, 2)[:, 0, 1], [5.0, 5.0, 10.0])
    with pytest.raises(ValueError):
        build_grid(cfg(layer_fractions=[1, 0, 1]), Units("metric"))
    c = cfg(layer_fractions=[1, 1, 1])
    del c["thickness"]
    with pytest.raises(ValueError):
        build_grid(c, Units("metric"))


def test_box_multipliers():
    g0 = build_grid(cfg(), Units("metric"))
    g = build_grid(cfg(box_multipliers=[{"name": "mud", "k": [2, 2], "permz": 0.01},
                                        {"name": "east", "i": [2, 2], "k": [1, 1], "perm": 2.0, "poro": 0.5}]),
                   Units("metric"))
    kz, kz0 = g.kz.reshape(3, 1, 2), g0.kz.reshape(3, 1, 2)
    np.testing.assert_allclose(kz[1], 0.01 * kz0[1])
    np.testing.assert_allclose(g.kx.reshape(3, 1, 2)[1], g0.kx.reshape(3, 1, 2)[1])     # only kz in the mud
    np.testing.assert_allclose(g.kx.reshape(3, 1, 2)[0, 0], [100.0, 200.0])
    np.testing.assert_allclose(g.poro.reshape(3, 1, 2)[0, 0], [0.2, 0.1])
    # the vertical transmissibility through the mud layer drops, the horizontal does not
    a, b = g.index(0, 0, 0), g.index(0, 0, 1)
    f = (g.L == a) & (g.R == b)
    f0 = (g0.L == a) & (g0.R == b)
    assert g.trans[f][0] < 0.05 * g0.trans[f0][0]
    with pytest.raises(ValueError):
        build_grid(cfg(box_multipliers=[{"name": "x", "k": [1, 1], "permzz": 2}]), Units("metric"))
