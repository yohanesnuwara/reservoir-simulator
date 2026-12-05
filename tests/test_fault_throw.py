"""Fault throw: across a thrown face the layers connect where they overlap (non-neighbour connections)."""
import numpy as np
import pytest

from test_faults import face_trans, grid_cfg


def test_zero_throw_is_layer_to_layer(tmp_path):
    g0 = grid_cfg(tmp_path, {"multiplier": 1.0}, rows="name,i,j,face\nF1,1,1,x\n")
    g = grid_cfg(tmp_path, {"multiplier": 1.0}, rows="name,i,j,face,throw\nF1,1,1,x,0\n")
    assert g.nf == g0.nf
    np.testing.assert_allclose(np.sort(g.trans), np.sort(g0.trans))


def test_half_layer_throw(tmp_path):
    # 2 layers of 10 m; B side (i=2) down 5 m: A0-B0 5 m, A1-B0 5 m, A1-B1 5 m; A0-B1 none
    g0 = grid_cfg(tmp_path, {"multiplier": 1.0}, rows="name,i,j,face\nF1,1,1,x\n")
    g = grid_cfg(tmp_path, {"multiplier": 0.5}, rows="name,i,j,face,throw\nF1,1,1,x,5\n")
    A = [g.index(0, 0, k) for k in range(2)]
    B = [g.index(1, 0, k) for k in range(2)]
    full = face_trans(g0, A[0], B[0])[0]
    np.testing.assert_allclose(face_trans(g, A[0], B[0]), 0.5 * 0.5 * full)
    np.testing.assert_allclose(face_trans(g, A[1], B[0]), 0.5 * 0.5 * full)
    np.testing.assert_allclose(face_trans(g, A[1], B[1]), 0.5 * 0.5 * full)
    assert face_trans(g, A[0], B[1]).size == 0
    assert g.fault_faces["F1"] == 3 and g.n_throw_connections == 3
    # the other faces untouched
    np.testing.assert_allclose(face_trans(g, g.index(1, 0, 0), g.index(2, 0, 0)),
                               face_trans(g0, g.index(1, 0, 0), g.index(2, 0, 0)))


def test_throw_beyond_the_column_seals_and_negative_throw(tmp_path):
    g = grid_cfg(tmp_path, {}, rows="name,i,j,face,throw\nF1,1,1,x,25\n")
    for k in range(2):
        for k2 in range(2):
            assert face_trans(g, g.index(0, 0, k), g.index(1, 0, k2)).size == 0
    g = grid_cfg(tmp_path, {}, rows="name,i,j,face,throw\nF1,1,1,y,-10\n")   # B side up a full layer
    assert face_trans(g, g.index(0, 0, 0), g.index(0, 1, 1)).size == 1
    assert face_trans(g, g.index(0, 0, 0), g.index(0, 1, 0)).size == 0


def test_throw_with_layer_range_raises(tmp_path):
    with pytest.raises(ValueError, match="throw"):
        grid_cfg(tmp_path, {}, rows="name,i,j,face,k1,k2,throw\nF1,1,1,x,1,1,5\n")
