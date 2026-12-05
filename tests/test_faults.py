"""grid.faults (like FAULTS + MULTFLT): a fault scales the transmissibility of the faces it cuts."""
import numpy as np
import pytest

from resim.grid import build_grid
from resim.units import Units


def grid_cfg(tmp_path, faults=None, rows="name,i,j,face\nF1,1,1,x\nF2,2,1,y\n"):
    (tmp_path / "faults.csv").write_text(rows)
    cfg = {"nx": 3, "ny": 2, "nz": 2, "dx": 100, "dy": 100, "dz": 10, "top": 2000, "porosity": 0.2, "permx": 100}
    if faults is not None:
        cfg["faults"] = dict(faults, file="faults.csv")
    return build_grid(cfg, Units("metric"), base_dir=str(tmp_path))


def face_trans(g, a, b):
    f = ((g.L == a) & (g.R == b)) | ((g.L == b) & (g.R == a))
    return g.trans[f]


def test_fault_multipliers(tmp_path):
    g0 = grid_cfg(tmp_path)
    g = grid_cfg(tmp_path, {"multiplier": 0.5, "multipliers": {"F2": 0.0}})
    for k in range(2):
        a, b = g.index(0, 0, k), g.index(1, 0, k)          # F1: (1,1)-(2,1), all layers
        np.testing.assert_allclose(face_trans(g, a, b), 0.5 * face_trans(g0, a, b))
        a, b = g.index(1, 0, k), g.index(1, 1, k)          # F2: (2,1)-(2,2) sealed: no face
        assert face_trans(g, a, b).size == 0 and face_trans(g0, a, b).size == 1
    assert g.fault_faces == {"F1": 2, "F2": 2}
    assert g.nf == g0.nf - 2
    # the other faces untouched
    a, b = g.index(1, 0, 0), g.index(2, 0, 0)
    np.testing.assert_allclose(face_trans(g, a, b), face_trans(g0, a, b))


def test_fault_layer_range_and_errors(tmp_path):
    g0 = grid_cfg(tmp_path)
    g = grid_cfg(tmp_path, {"multiplier": 0.0}, rows="name,i,j,face,k1,k2\nF1,1,1,x,2,2\n")
    assert face_trans(g, g.index(0, 0, 0), g.index(1, 0, 0)).size == 1
    assert face_trans(g, g.index(0, 0, 1), g.index(1, 0, 1)).size == 0
    with pytest.raises(ValueError):
        grid_cfg(tmp_path, {"multiplier": 0.1, "multipliers": {"nope": 0.0}})
    with pytest.raises(ValueError):
        grid_cfg(tmp_path, {"multiplier": 0.1}, rows="name,i,j,face\nF1,3,1,x\n")


def test_fault_groups(tmp_path):
    g0 = grid_cfg(tmp_path)
    g = grid_cfg(tmp_path, {"multiplier": 1.0, "groups": {"both": ["F1", "F2"]}, "multipliers": {"both": 0.25, "F2": 0.5}})
    a, b = g.index(0, 0, 0), g.index(1, 0, 0)
    np.testing.assert_allclose(face_trans(g, a, b), 0.25 * face_trans(g0, a, b))    # by group
    a, b = g.index(1, 0, 0), g.index(1, 1, 0)
    np.testing.assert_allclose(face_trans(g, a, b), 0.5 * face_trans(g0, a, b))     # own name wins
    with pytest.raises(ValueError):
        grid_cfg(tmp_path, {"groups": {"x": ["F9"]}})
