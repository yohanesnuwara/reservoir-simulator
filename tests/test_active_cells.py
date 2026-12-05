"""Inactive cells (grid.active, like ACTNUM): dropped from the system, numbered out, and a model with them gives
the same answer as the smaller grid it reduces to."""
import numpy as np
import pytest

from resim.grid import build_grid
from resim.model import build_model
from resim.simulator import ReportStep
from resim.units import Units
from resim.wells import Control

U = Units("metric")


def gas_cfg(nx, ntg, active=None):
    g = {"nx": nx, "ny": 1, "nz": 1, "dx": 200, "dy": 200, "dz": 20, "top": 2000, "porosity": 0.2,
         "permx": 50, "ntg": ntg}
    if active:
        g["active"] = active
    return {"units": "metric", "grid": g, "rock": {"compressibility": 0.0},
            "pvt": {"source": "correlations", "api": 40, "gas_gravity": 0.65, "temperature": 90, "pb": 50},
            "relperm": {"swc": 0.2, "sorw": 0.2, "sorg": 0.1, "sgc": 0.05, "krw_max": 0.5, "kro_max": 1.0,
                        "krg_max": 0.8, "nw": 2.0, "now": 2.0, "ng": 2.0, "nog": 2.0},
            "initial": {"datum_depth": 2010, "datum_pressure": 250, "owc": 2500, "goc": 2500},
            "wells": [{"name": "G", "type": "producer", "i": 1, "j": 1}]}


def test_mask_numbers_out_the_inactive_cells():
    cfg = {"nx": 4, "ny": 3, "nz": 2, "dx": 100, "dy": 50, "dz": 10, "top": 2000, "porosity": 0.2, "permx": 100,
           "ntg": np.tile([0.8, 0.8, 0.01, 0.8], 6).tolist(), "active": {"min_ntg": 0.05}}
    g = build_grid(cfg, U)
    assert g.n_total == 24 and g.n == 18
    assert g.index(2, 0, 0) == -1 and g.index(3, 0, 0) == 2
    assert np.all(g.i != 2) and np.all(g.ntg > 0.05)
    assert g.L.max() < g.n and g.R.max() < g.n
    assert not np.any(g.trans <= 0)
    # no connection across the inactive column: i = 1 and i = 3 cells are never joined
    assert not np.any(np.abs(g.i[g.L] - g.i[g.R]) > 1)
    full = g.to_full(g.pv0)
    assert np.isnan(full[2]) and np.allclose(full[g.full_index], g.pv0)
    bottom, _ = g.boundary_cells("bottom")
    assert np.all(g.k[bottom] == 1) and bottom.size == 9


def test_inactive_cells_give_the_reduced_grid():
    """Cells 4-5 of a 5-cell row made inactive must run exactly like a 3-cell row."""
    rates = [2e5, 2e5, 1e5]
    def run(cfg):
        m = build_model(cfg)
        sim = m.simulator()
        steps = [ReportStep(t_end=60.0 * (k + 1), controls={"G": Control("grat", q, 20.0)}) for k, q in enumerate(rates)]
        return m, sim.run(steps)
    m5, r5 = run(gas_cfg(5, [0.9, 0.9, 0.9, 0.01, 0.01], {"min_ntg": 0.05}))
    m3, r3 = run(gas_cfg(3, 0.9))
    assert m5.grid.n == 3
    assert np.allclose(r5.wells["G"]["bhp"], r3.wells["G"]["bhp"], rtol=1e-10)
    assert np.allclose(r5.field["pressure"], r3.field["pressure"], rtol=1e-10)


def test_completion_in_an_inactive_cell_is_refused():
    cfg = gas_cfg(3, [0.9, 0.9, 0.01], {"min_ntg": 0.05})
    cfg["wells"] = [{"name": "G", "type": "producer", "i": 3, "j": 1}]
    with pytest.raises(ValueError, match="inactive"):
        build_model(cfg)


def test_aquifer_side_follows_the_edge_of_the_active_cells():
    """A lateral aquifer on y+ joins the last active cell of every column of i (a fairway's down-dip edge), not the
    grid's outer row, which is inactive here; the i and depth filters narrow it further."""
    from resim.aquifer import build_aquifer
    ntg = np.full((2, 4, 5), 0.8)                     # (nz, ny, nx)
    ntg[:, 3, :] = 0.01                               # row j = 4 inactive everywhere
    ntg[:, 2, 3:] = 0.01                              # and row j = 3 for i = 4, 5: the edge steps in
    cfg = {"nx": 5, "ny": 4, "nz": 2, "dx": 100, "dy": 50, "dz": 10, "top": 2000, "porosity": 0.2, "permx": 100,
           "ntg": ntg.ravel().tolist(), "active": {"min_ntg": 0.05}}
    g = build_grid(cfg, U)
    c, area = g.boundary_cells("y+")
    assert sorted(set(zip(g.i[c], g.j[c]))) == [(0, 2), (1, 2), (2, 2), (3, 1), (4, 1)]
    assert np.allclose(area, 100 * 10 * 0.8)
    assert g.boundary_cells("y-")[0].size == 10 and np.all(g.j[g.boundary_cells("y-")[0]] == 0)
    p = np.full(g.n, 200.0)
    aq = build_aquifer({"location": "y+", "i": [2, 4], "min_depth": 2010, "pore_volume": 1e7,
                        "productivity_index": 5}, g, U, p, g.pv0.sum())
    assert sorted(zip(g.i[aq.cells], g.j[aq.cells], g.k[aq.cells])) == [(1, 2, 1), (2, 2, 1), (3, 1, 1)]
    with pytest.raises(ValueError, match="no cell left"):
        build_aquifer({"location": "y+", "min_depth": 9000, "productivity_index": 5}, g, U, p, g.pv0.sum())
