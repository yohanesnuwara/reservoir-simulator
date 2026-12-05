"""Grid with a thickness map (proportional layers) and wells given as completed cells (horizontal wells)."""
import numpy as np
import pytest

from resim.grid import build_grid
from resim.units import Units
from resim.wells import build_wells, peaceman_wi

U = Units("metric")


def grid_cfg(**extra):
    cfg = {"nx": 4, "ny": 3, "nz": 2, "dx": 100, "dy": 50, "dz": [1, 3], "top": 2000,
           "porosity": 0.2, "permx": 100, "kv_kh": 0.1}
    cfg.update(extra)
    return cfg


def test_thickness_map_proportional_layers():
    th = np.arange(1, 13, dtype=float).reshape(3, 4) * 4.0       # 4 .. 48 m
    g = build_grid(grid_cfg(thickness=th.tolist()), U)
    dz = g.dz.reshape(2, 3, 4)
    assert np.allclose(dz[0], 0.25 * th) and np.allclose(dz[1], 0.75 * th)
    top = g.top.reshape(2, 3, 4)
    assert np.allclose(top[0], 2000.0)
    assert np.allclose(top[1], 2000.0 + 0.25 * th)               # layer 2 starts below layer 1 of its own column
    assert np.allclose(g.depth, g.top + 0.5 * g.dz)
    assert np.isclose(g.bulk_volume.sum(), (th * 100 * 50).sum())
    # vertical transmissibility uses each cell's own thickness
    z = np.where(np.isin(g.L, np.arange(12)) & (g.R == g.L + 12))[0]
    assert z.size == 12


def test_scalar_thickness_equals_layer_cake():
    a = build_grid(grid_cfg(thickness=8.0), U)
    b = build_grid(grid_cfg(dz=[2, 6]), U)
    for attr in ("dz", "top", "depth", "pv0", "trans"):
        assert np.allclose(getattr(a, attr), getattr(b, attr)), attr


def test_thickness_must_fit_and_be_positive():
    with pytest.raises(ValueError):
        build_grid(grid_cfg(thickness=[1.0, 2.0]), U)
    with pytest.raises(ValueError):
        build_grid(grid_cfg(thickness=np.zeros((3, 4)).tolist()), U)


def test_horizontal_well_index_is_vertical_formula_turned_on_its_side():
    g = build_grid(grid_cfg(dz=[50, 50], kv_kh=0.3), U)
    # a well along x sees ky*ntg and kz across it, cell sizes dy and dz, open length dx
    c = np.array([g.index(1, 1, 0)])
    wi_x = peaceman_wi(g, c, 0.1, 0.0, ["x"])[0]
    k1, k2, d1, d2, h = g.ky[c][0], g.kz[c][0], g.dy[c][0], g.dz[c][0], g.dx[c][0]
    r = np.sqrt(k2 / k1)
    re = 0.28 * np.sqrt(r * d1 ** 2 + d2 ** 2 / r) / (r ** 0.5 + r ** -0.5)
    from resim.units import DARCY
    assert np.isclose(wi_x, DARCY * 2 * np.pi * np.sqrt(k1 * k2) * h / np.log(re / 0.1))
    # half the open length gives half the index
    assert np.isclose(peaceman_wi(g, c, 0.1, 0.0, ["x"], [0.5 * h])[0], 0.5 * wi_x)
    # the vertical default is unchanged
    assert np.isclose(peaceman_wi(g, c, 0.1, 0.0)[0], peaceman_wi(g, c, 0.1, 0.0, ["z"])[0])


def test_completions_build_a_horizontal_well():
    g = build_grid(grid_cfg(), U)
    wells = build_wells([
        {"name": "H", "completions": [[1, 2, 1, "x"], {"i": 2, "j": 2, "k": 1, "dir": "x", "length": 40},
                                      [3, 2, 2, "x", 60]], "ref_depth": 2001},
        {"name": "V", "i": 4, "j": 3, "perforations": [1, 2]}], g, U)
    h, v = wells
    assert list(h.cells) == [g.index(0, 1, 0), g.index(1, 1, 0), g.index(2, 1, 1)]
    assert h.i == 1 and h.j == 2 and h.layers == [1, 1, 2] and h.ref_depth == 2001
    full = peaceman_wi(g, h.cells[:1], 0.1, 0.0, ["x"])[0]
    assert np.isclose(h.wi[1], 0.4 * full)                       # 40 m of a 100 m cell
    assert list(v.cells) == [g.index(3, 2, 0), g.index(3, 2, 1)]
    with pytest.raises(ValueError):
        build_wells([{"name": "B", "completions": [[5, 1, 1]]}], g, U)
    with pytest.raises(ValueError):
        build_wells([{"name": "B", "completions": [[1, 1, 1], [1, 1, 1]]}], g, U)
