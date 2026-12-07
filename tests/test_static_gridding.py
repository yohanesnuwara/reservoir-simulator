"""resim.static: grid from surfaces and fault polygons, GRDECL round trip, polygon tools."""
import numpy as np
import pytest

from resim.static.gridding import GridFrame, GridOptions, build_grid, connected_columns, fault_blocks, fault_faces
from resim.static.grdecl import CornerPointGrid, read_grdecl, write_grdecl, write_property
from resim.static.polygons import in_polygons, segments_cross, strike_deg
from resim.static.surfaces import LatticeSurface


def plane(z0=1000.0, gx=0.0, gy=0.0, step=10.0, n=61, throw=0.0, fault_x=None):
    """A lattice surface z = z0 + gx x + gy y on [0, (n-1) step]^2, dropped by `throw` east of fault_x."""
    il, xl = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    x, y = il * step, xl * step
    z = z0 + gx * x + gy * y
    if fault_x is not None:
        z = z + np.where(x > fault_x, throw, 0.0)
    return LatticeSurface.from_points(il.ravel(), xl.ravel(), x.ravel(), y.ravel(), z.ravel(), name="plane")


def test_surface_sample_is_exact_on_a_plane():
    s = plane(gx=0.1, gy=-0.05)
    x, y = np.array([12.3, 250.0, 599.0]), np.array([33.3, 101.0, 2.0])
    assert np.allclose(s.sample(x, y), 1000 + 0.1 * x - 0.05 * y)
    assert np.isnan(s.sample(np.array([700.0]), np.array([10.0]))[0])


def test_blank_and_fill_takes_each_side():
    s = plane(throw=30.0, fault_x=300.0)
    gap = [np.array([[280, -10], [320, -10], [320, 700], [280, 700]], float)]
    f = s.blank(gap).fill_nearest()
    assert f.sample(np.array([285.0]), np.array([300.0]))[0] == pytest.approx(1000.0)
    assert f.sample(np.array([315.0]), np.array([300.0]))[0] == pytest.approx(1030.0)


def test_polygon_tools():
    sq = [np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)]
    assert in_polygons(sq, np.array([5.0, 15.0]), np.array([5.0, 5.0])).tolist() == [True, False]
    assert segments_cross(sq, [-5.0, -5.0], [5.0, 20.0], [15.0, 15.0], [5.0, 20.0], step=1.0).tolist() == [0, -1]
    north = [np.array([[0, 0], [2, 0], [2, 100], [0, 100]], float)]
    assert strike_deg(north) == pytest.approx(0.0, abs=1e-6) or strike_deg(north) == pytest.approx(180.0, abs=1e-6)


def test_frame_round_trip_and_rotation():
    f = GridFrame(1000.0, 2000.0, azimuth_deg=30.0, nx=4, ny=3, dx=50.0, dy=25.0)
    x, y = f.points(np.array([1.5]), np.array([2.0]))
    fi, fj = f.locate(x, y)
    assert fi[0] == pytest.approx(1.5) and fj[0] == pytest.approx(2.0)
    ui, uj = f.axes
    assert uj @ np.array([np.sin(np.radians(30)), np.cos(np.radians(30))]) == pytest.approx(1.0)
    assert ui @ uj == pytest.approx(0.0)


def test_unfaulted_grid_is_sealed_and_follows_the_surfaces():
    top, base = plane(z0=1000.0, gx=0.05), plane(z0=1060.0, gx=0.05)
    f = GridFrame(50.0, 50.0, 0.0, nx=10, ny=8, dx=40.0, dy=40.0)
    fx, fy = fault_faces(f, [])
    g = build_grid(f, top, base, nz=6, fault_x=fx, fault_y=fy)
    assert g.actnum.all() and not g.faults
    z = g.zcorn                                            # (nz, 2, ny, 2, nx, 2)
    assert np.allclose(z[:, :, :, :, :-1, 1], z[:, :, :, :, 1:, 0])      # shared corners along i
    assert np.allclose(z[:, :, :-1, 1], z[:, :, 1:, 0])                   # and along j
    assert np.allclose(g.thickness(), 10.0)                               # 60 m / 6 layers
    xc, _, zc = g.cell_centers()
    assert np.allclose(zc[0], 1000 + 0.05 * xc[0] + 5.0)


def test_fault_gives_a_throw_and_faults_records():
    top = plane(z0=1000.0, throw=40.0, fault_x=300.0)
    base = plane(z0=1050.0, throw=40.0, fault_x=300.0)
    gap = [np.array([[290, -10], [310, -10], [310, 700], [290, 700]], float)]
    top, base = top.blank(gap).fill_nearest(), base.blank(gap).fill_nearest()
    f = GridFrame(100.0, 100.0, 0.0, nx=8, ny=5, dx=50.0, dy=50.0)      # fault between i = 3 and 4
    fx, fy = fault_faces(f, gap)
    assert (fx[:, 3] == 0).all() and (fx[:, [0, 1, 2, 4, 5, 6]] == -1).all() and (fy == -1).all()
    g = build_grid(f, top, base, nz=5, fault_x=fx, fault_y=fy)
    ztop = g.zcorn[0, 0]                                   # (ny, 2, nx, 2)
    assert np.allclose(ztop[:, :, 3, 1], 1000.0) and np.allclose(ztop[:, :, 4, 0], 1040.0)
    assert len(g.faults) == 5 and all(r[7] == "X" and r[1] == 4 and r[6] == 5 for r in g.faults)
    blocks = fault_blocks(g.actnum[0], fx, fy)
    assert set(np.unique(blocks)) == {1, 2}


def test_inactive_where_pinched_or_outside():
    top, base = plane(z0=1000.0), plane(z0=1000.0, gx=0.1)               # thickness 0.1 x
    f = GridFrame(0.0, 0.0, 0.0, nx=6, ny=2, dx=100.0, dy=100.0)
    fx, fy = fault_faces(f, [])
    g = build_grid(f, top, base, nz=2, fault_x=fx, fault_y=fy, opts=GridOptions(min_thickness=12.0))
    assert g.actnum[0, 0].tolist() == [False, True, True, True, True, True]
    f2 = GridFrame(500.0, 0.0, 0.0, nx=3, ny=1, dx=100.0, dy=100.0)    # runs off the lattice
    fx, fy = fault_faces(f2, [])
    assert build_grid(f2, top, base, nz=1, fault_x=fx, fault_y=fy).actnum[0, 0].tolist() == [True, False, False]


def test_connected_columns_stop_at_faults():
    ok = np.ones((3, 4), bool)
    fx = -np.ones((3, 3), int)
    fx[:, 1] = 0                                           # a fault between i = 1 and 2, all rows
    reg = connected_columns(ok, [(0, 0)], fx, -np.ones((2, 4), int))
    assert reg[:, :2].all() and not reg[:, 2:].any()


def test_grdecl_round_trip(tmp_path):
    top, base = plane(z0=1000.0, gx=0.02, gy=0.01), plane(z0=1030.0, gx=0.02, gy=0.01)
    f = GridFrame(30.0, 30.0, 15.0, nx=5, ny=4, dx=60.0, dy=60.0)
    gap = [np.array([[150, -10], [170, -10], [170, 700], [150, 700]], float)]
    fx, fy = fault_faces(f, gap)
    g = build_grid(f, top, base, nz=3, fault_x=fx, fault_y=fy)
    p = tmp_path / "g.grdecl"
    write_grdecl(g, p, header="test")
    h = CornerPointGrid.from_files(p)
    assert (h.nx, h.ny, h.nz) == (5, 4, 3)
    assert np.allclose(h.zcorn, g.zcorn, atol=1e-3) and np.allclose(h.coord, g.coord, atol=1e-3)
    assert (h.actnum == g.actnum).all() and h.faults == g.faults
    v = np.arange(g.nx * g.ny * g.nz, dtype=float).reshape(g.shape) / 7
    write_property(tmp_path / "p.grdecl", "VSH", v, note="any keyword")
    assert np.allclose(read_grdecl(tmp_path / "p.grdecl")["VSH"].reshape(g.shape), v, rtol=1e-4)


def test_fill_gaps_leaves_outside_holes_alone():
    s = plane(throw=30.0, fault_x=300.0)
    s.z[:, -5:] = np.nan                                   # a hole outside any gap (edge of the survey)
    gap = [np.array([[280, -10], [320, -10], [320, 700], [280, 700]], float)]
    f = s.fill_gaps(gap)
    assert np.isnan(f.z[:, -5:]).all()
    assert f.sample(np.array([315.0]), np.array([300.0]))[0] == pytest.approx(1030.0)


def test_column_inside_a_gap_joins_its_own_side():
    # a 30 m wide gap whose middle is at x = 312: the column centred at x = 300 lies inside it, nearer
    # the west outline, so only its east face is a fault face
    top = plane(z0=1000.0, throw=40.0, fault_x=312.0).fill_gaps(
        [np.array([[297, -10], [327, -10], [327, 700], [297, 700]], float)])
    gap = [np.array([[297, -10], [327, -10], [327, 700], [297, 700]], float)]
    f = GridFrame(75.0, 100.0, 0.0, nx=8, ny=4, dx=50.0, dy=50.0)        # centres at x = 100, 150, ... 450
    fx, fy = fault_faces(f, gap)
    assert (fx[:, 4] == 0).all() and (fx[:, 3] == -1).all() and (fy == -1).all()
    assert np.allclose(top.sample(np.array([300.0]), np.array([200.0])), 1000.0)
