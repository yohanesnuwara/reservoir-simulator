"""Regions: named boxes with perm / poro multipliers and transmissibility multipliers between them."""
import numpy as np

from resim.config import set_by_path
from resim.grid import build_grid
from resim.units import Units

U = Units("metric")


def cfg(**regions):
    return {"nx": 6, "ny": 2, "nz": 2, "dx": 100, "dy": 100, "dz": 10, "top": 2000, "porosity": 0.2,
            "permx": 100, "kv_kh": 0.1,
            "regions": {"boxes": [{"name": "south", "i": [1, 3]}, {"name": "north", "i": [4, 6]}], **regions}}


def test_boxes_and_multipliers():
    g = build_grid(cfg(multipliers={"north": {"perm": 2.0, "poro": 0.5}}), U)
    assert g.region_names == ["rest", "south", "north"]
    north = g.region == 2
    assert np.all(g.i[north] >= 3) and np.all(g.i[~north] <= 2) and not np.any(g.region == 0)
    assert np.allclose(g.kx[north], 200.0) and np.allclose(g.kx[~north], 100.0)
    assert np.allclose(g.kz[north], 20.0) and np.allclose(g.poro[north], 0.1)


def test_trans_between_regions():
    base = build_grid(cfg(), U)
    half = build_grid(cfg(trans={"south-north": 0.5}), U)
    seal = build_grid(cfg(trans={"north-south": 0.0}), U)
    cross = lambda g: (g.region[g.L] != g.region[g.R])
    assert cross(base).sum() == 4                       # 2 rows x 2 layers across the i = 3 | 4 boundary
    assert np.allclose(half.trans[cross(half)], 0.5 * base.trans[cross(base)])
    assert np.allclose(half.trans[~cross(half)], base.trans[~cross(base)])
    assert cross(seal).sum() == 0 and seal.nf == base.nf - 4


def test_region_parameters_by_path():
    c = cfg(multipliers={"north": {"perm": 1.0}}, trans={"south-north": 1.0})
    set_by_path(c, "regions.multipliers.north.perm", 3.0)
    set_by_path(c, "regions.multipliers.south.poro", 0.8)
    set_by_path(c, "regions.trans.south-north", 0.1)
    g = build_grid(c, U)
    assert np.allclose(g.kx[g.region == 2], 300.0) and np.allclose(g.poro[g.region == 1], 0.16)
    ref = cfg(multipliers={"north": {"perm": 3.0}, "south": {"poro": 0.8}})
    r = build_grid(ref, U)
    x, xr = g.region[g.L] != g.region[g.R], r.region[r.L] != r.region[r.R]
    assert np.allclose(g.trans[x], 0.1 * r.trans[xr]) and np.allclose(g.trans[~x], r.trans[~xr])
