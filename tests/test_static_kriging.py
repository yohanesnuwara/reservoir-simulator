"""resim.static.kriging: upscaling log samples into cells, variogram fit, simple kriging."""
import numpy as np
import pytest

from resim.static.gridding import GridFrame, build_grid, fault_faces
from resim.static.kriging import KrigingOptions, cov, fit_variogram, simple_krige, upscale, vertical_trend
from resim.static.surfaces import LatticeSurface


def flat(z0, n=41, step=10.0):
    il, xl = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return LatticeSurface.from_points(il.ravel(), xl.ravel(), il.ravel() * step, xl.ravel() * step,
                                      np.full(n * n, z0), name="flat")


def small_grid():
    f = GridFrame(0.0, 0.0, 0.0, nx=4, ny=4, dx=100.0, dy=100.0)
    fx, fy = fault_faces(f, [])
    return build_grid(f, flat(1000.0), flat(1010.0), nz=2, fault_x=fx, fault_y=fy)


def test_upscale_puts_samples_in_their_cells():
    g = small_grid()                                       # layers 1000-1005, 1005-1010
    s = dict(e=np.array([150.0, 150.0, 150.0, 350.0]), n=np.array([250.0, 250.0, 250.0, 50.0]),
             z=np.array([1001.0, 1002.0, 1007.0, 1003.0]), phi=np.array([0.2, 0.3, 0.1, 0.25]),
             k=np.array([100.0, 1.0, 50.0, 10.0]), vsh=np.zeros(4), net=np.ones(4),
             well=np.array(["A", "A", "A", "B"]))
    cells, sc = upscale(g, g.actnum, s, KrigingOptions(max_lateral=80.0))
    order = np.argsort(cells["flat"])
    got = {(int(cells["k"][n]), int(cells["j"][n]), int(cells["i"][n])): n for n in order}
    a = got[(0, 2, 1)]
    assert cells["phi"][a] == pytest.approx(0.25) and cells["n"][a] == 2
    assert 10 ** cells["logk"][a] == pytest.approx(50.5)                     # arithmetic mean
    assert 10 ** cells["lkvkh"][a] == pytest.approx((2 / (1 / 100 + 1 / 1)) / 50.5)   # harmonic / arithmetic
    assert (0, 0, 3) in got and (1, 2, 1) in got
    assert np.ravel_multi_index((0, 2, 1), g.shape) == sc[0] == sc[1]


def test_simple_kriging_honours_data_without_nugget_and_returns_to_zero_far_away():
    m = dict(nugget=0.0, structs=[(1.0, 300.0, 5.0), (0.0, 300.0, np.inf)], var=1.0)
    data = (np.array([0.0, 500.0]), np.array([0.0, 0.0]), np.array([0, 0]))
    resid = np.array([1.0, -0.5])
    targ = (np.array([0.0, 500.0, 5000.0]), np.array([0.0, 0.0, 0.0]), np.array([0, 0, 0]))
    est, sd = simple_krige(m, data, resid, targ)
    assert est[0] == pytest.approx(1.0, abs=1e-4) and est[1] == pytest.approx(-0.5, abs=1e-4)
    assert abs(est[2]) < 1e-6 and sd[2] == pytest.approx(1.0, abs=1e-6) and sd[0] < 0.01


def test_covariance_is_anisotropic_between_lateral_and_vertical():
    m = dict(nugget=0.0, structs=[(1.0, 1000.0, 2.0)], var=1.0)
    c = cov(m, np.array([0.0]), np.array([0.0]), np.array([0]), np.array([100.0, 0.0]), np.array([0.0, 0.0]),
            np.array([0, 2]))
    assert c[0, 0] > c[0, 1]                               # 100 m sideways is closer than 2 layers down


def test_vertical_trend_fills_and_smooths():
    t = vertical_trend(np.array([0, 0, 4]), np.array([0.1, 0.3, 0.6]), 5, KrigingOptions(trend_smooth=0))
    assert t[0] == pytest.approx(0.2) and t[4] == pytest.approx(0.6) and t[2] == pytest.approx(0.4)


def test_variogram_fit_returns_a_valid_model():
    rng = np.random.default_rng(1)
    n = 400
    cells = dict(x=rng.uniform(0, 3000, n), y=rng.uniform(0, 3000, n), k=rng.integers(0, 20, n),
                 well=np.array([f"W{i % 20}" for i in range(n)]))
    v = rng.normal(size=n)
    m, _ = fit_variogram(cells, v)
    assert m["nugget"] >= 0 and all(s >= 0 for s, _, _ in m["structs"])
    assert m["nugget"] + sum(s for s, _, _ in m["structs"]) == pytest.approx(v.var(), rel=1e-6)
