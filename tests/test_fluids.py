"""resim.fluids: Peng-Robinson EOS, characterisation, PVT experiments and black-oil tables."""
import numpy as np
import pytest

from resim.fluids import characterize as ch
from resim.fluids import experiments as ex
from resim.fluids.eos import Fluid, V_STD


def binary(names=("C1", "nC5")):
    P = ch.PURE
    return Fluid(list(names), [P[n]["mw"] for n in names], [P[n]["tc"] for n in names], [P[n]["pc"] for n in names],
                 [P[n]["omega"] for n in names], [P[n]["vc"] for n in names], np.zeros(len(names)),
                 np.zeros((len(names), len(names))))


# a black oil like a North Sea Hugin oil (mol %, M, SG), short enough for fast tests
OIL = [("N2", 0.5, 28.01, None), ("CO2", 3.0, 44.01, None), ("C1", 42.0, 16.04, None), ("C2", 6.0, 30.07, None),
       ("C3", 5.0, 44.10, None), ("nC4", 3.0, 58.12, None), ("nC5", 2.5, 72.15, None), ("C6", 2.0, 84.0, 0.67),
       ("C7", 3.0, 96.0, 0.74), ("C8", 3.0, 107.0, 0.76), ("C9", 2.5, 121.0, 0.78), ("C10+", 27.5, 300.0, 0.90)]
GROUPS = [("C6", 6, 6), ("C7-C9", 7, 9), ("C10-C19", 10, 19), ("C20+", 20, None)]


@pytest.fixture(scope="module")
def oil():
    return ch.fluid(ch.lump(ch.expand(OIL), GROUPS))


def test_pure_methane_is_one_phase_and_near_ideal_at_low_pressure():
    fl = binary()
    v, z = fl.molar_volume([1, 0], 1.01325, 300.0)
    assert z == pytest.approx(1.0, abs=0.01)
    assert fl.stable([1, 0], 100.0, 300.0)


def test_flash_satisfies_material_balance_and_equal_fugacities():
    fl = binary()
    zf = np.array([0.5, 0.5])
    f = fl.flash(zf, 50.0, 377.6)
    assert f.phases == 2 and 0 < f.beta < 1
    np.testing.assert_allclose((1 - f.beta) * f.x + f.beta * f.y, zf, atol=1e-10)
    lpl, _ = fl.ln_phi(f.x, 50.0, 377.6, "liq")
    lpv, _ = fl.ln_phi(f.y, 50.0, 377.6, "vap")
    np.testing.assert_allclose(np.log(f.x) + lpl, np.log(f.y) + lpv, atol=1e-8)
    assert f.rho_liq > f.rho_vap


def test_bubble_point_separates_one_phase_from_two():
    fl = binary()
    pb = fl.bubble_point([0.3, 0.7], 377.6)
    assert fl.stable([0.3, 0.7], pb + 1.0, 377.6)
    assert not fl.stable([0.3, 0.7], pb - 1.0, 377.6)


def test_gamma_split_conserves_moles_and_molar_mass():
    n, z, m = ch.gamma_split(0.1, 500.0, 20)
    assert z.sum() == pytest.approx(0.1, rel=1e-9)
    assert np.sum(z * m) / z.sum() == pytest.approx(500.0, rel=1e-6)
    assert n[0] == 20 and np.all(np.diff(m) > 0)


def test_characterised_fractions_reproduce_their_own_density(oil):
    fl, z = oil
    for i in np.flatnonzero(np.isfinite(fl.sg)):
        x = np.zeros(fl.n)
        x[i] = 1
        assert fl.density(x, 1.01325, 288.15, "liq") == pytest.approx(fl.sg[i] * 999.0, rel=1e-6)


def test_differential_liberation_is_consistent(oil):
    fl, z = oil
    d = ex.differential_liberation(fl, z, 100.0, [200, 150, 100, 50, 1.01325])
    assert np.all(np.diff(d["rsd"]) < 0) and d["rsd"][-1] == 0
    assert np.all(np.diff(d["bod"]) < 0)
    assert np.all(np.diff(d["rho"]) > 0)                    # oil gets denser as gas leaves


def test_black_oil_table_through_a_separator(oil):
    fl, z = oil
    b = ex.black_oil(fl, z, 100.0, [1.01325, 50, 100, 150, 200], [(30.0, 30.0), (1.01325, 15.0)])
    assert np.all(np.diff(b["rs"]) < 0) and np.all(np.diff(b["bo"]) < 0)        # tables run from pb down
    assert b["rsi"] == pytest.approx(b["rs"][0], rel=1e-9)
    assert b["co"] > 0 and b["cmu"] > 0 and 1.0 < b["bob"] < 2.5
    s1 = ex.separator(fl, z, [(1.01325, 15.0)])
    assert s1["gas_sm3"] == pytest.approx(V_STD * sum(n for n, _ in s1["gas"]))


def test_gravity_grading_makes_deeper_oil_heavier(oil):
    fl, z = oil
    (p0, z0), (p1, z1) = ex.grading(fl, z, 300.0, 3000.0, 100.0, [3000.0, 3200.0])
    assert p0 == pytest.approx(300.0, rel=1e-6)
    assert float(z1 @ fl.mw) > float(z0 @ fl.mw)            # heavier with depth
    assert 300.0 + 10 < p1 < 300.0 + 20                       # oil gradient ~0.07 bar/m over 200 m


@pytest.mark.parametrize("z1", [0.12, 0.5, 0.65])        # near the bubble point, middle, near the dew point
def test_stability_k_puts_an_unstable_feed_inside_the_two_phase_region(z1):
    fl = binary()
    zf = np.array([z1, 1 - z1])
    stable, _, lnk = fl.stability(zf, 30.0, 377.6)
    assert not stable
    beta = fl.rachford_rice(zf, np.exp(lnk))
    assert 0.0 < beta < 1.0                     # a start strictly inside, not on the edge
    f = fl.flash(zf, 30.0, 377.6)
    assert f.phases == 2 and f.rho_liq > f.rho_vap


def test_srk_form_flashes_and_differs_from_pr():
    P = ch.PURE
    names = ("C1", "nC5")
    args = ([P[n]["mw"] for n in names], [P[n]["tc"] for n in names], [P[n]["pc"] for n in names],
            [P[n]["omega"] for n in names], [P[n]["vc"] for n in names], np.zeros(2), np.zeros((2, 2)))
    pr, srk = Fluid(list(names), *args), Fluid(list(names), *args, form="srk")
    zf = np.array([0.3, 0.7])
    f = srk.flash(zf, 50.0, 377.6)
    assert f.phases == 2
    np.testing.assert_allclose((1 - f.beta) * f.x + f.beta * f.y, zf, atol=1e-10)
    assert srk.bubble_point(zf, 377.6) != pytest.approx(pr.bubble_point(zf, 377.6), rel=1e-3)
    # unshifted liquid: SRK is less dense than PR (its known liquid-volume bias)
    assert srk.density([0, 1], 1.01325, 288.15, "liq") < pr.density([0, 1], 1.01325, 288.15, "liq")
