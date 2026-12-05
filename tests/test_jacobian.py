"""The AD Jacobian must match a finite-difference Jacobian of the residual."""
import numpy as np

from conftest import oil_config
from resim.model import build_model
from resim.units import GRAVITY
from resim.wells import Control


def _perturbed_state(sim, seed=3):
    rng = np.random.default_rng(seed)
    s = sim.state.copy()
    s.p = s.p * (1.0 + 0.03 * rng.standard_normal(s.p.size))
    s.sw = np.clip(s.sw + 0.15 * rng.random(s.sw.size), 0.0, 0.95)
    # make some saturated cells carry free gas, keep undersaturated cells below Rs_sat
    sg = np.where(s.sat, 0.02 + 0.1 * rng.random(s.p.size), 0.0)
    rs_sat = sim.pvt.rs_sat(s.p)
    s.x = np.where(s.sat, np.minimum(sg, 1.0 - s.sw - 0.01), 0.8 * rs_sat)
    return s


def test_jacobian_matches_finite_differences():
    _check_jacobian(aquifer_drop=0.0)


def test_jacobian_with_backflow_to_the_aquifer():
    """Aquifer pressure below the cells: water flows out, scaled by the cells' water mobility."""
    _check_jacobian(aquifer_drop=200.0)


def _check_jacobian(aquifer_drop):
    m = build_model(oil_config())
    sim = m.simulator()
    sim.aquifer.pa -= m.units.to_internal(aquifer_drop, "pressure") if aquifer_drop else 0.0
    assert sim.state.sat.any() and (~sim.state.sat).any(), "need both hydrocarbon states"
    u = m.units
    sim._set_controls({
        "P1": Control("lrat", u.to_internal(800, "liquid_rate"), u.to_internal(500, "pressure")),
        "I1": Control("rate", u.to_internal(600, "water_rate"), u.to_internal(9000, "pressure")),
        "G1": Control("bhp", u.to_internal(3300, "pressure")),
    })
    s0 = sim.state.copy()
    m0 = sim.masses(s0)[:3]
    s = _perturbed_state(sim)
    s.bhp = np.array([s.p[w.cells].mean() + (-60.0 if w.is_producer else 60.0) for w in m.wells])
    head = GRAVITY * sim._well_density(s)
    dt = 7.0
    R, J, _ = sim.assemble(s, m0, dt, head)
    J = J.toarray()
    n = sim.n

    def resid(st):
        return sim.assemble(st, m0, dt, head, need_jac=False)[0]

    Jfd = np.zeros_like(J)
    for j in range(sim.N):
        sp, sm = s.copy(), s.copy()
        if j < 3 * n:
            cell, var = divmod(j, 3)
            arr = ("p", "sw", "x")[var]
            v = getattr(s, arr)[cell]
            h = 1e-6 * max(abs(v), 1e-2)
            getattr(sp, arr)[cell] += h
            getattr(sm, arr)[cell] -= h
        else:
            k = j - 3 * n
            h = 1e-6 * max(abs(s.bhp[k]), 1.0)
            sp.bhp[k] += h
            sm.bhp[k] -= h
        Jfd[:, j] = (resid(sp) - resid(sm)) / (2 * h)

    # the rate-well regularisation term is intentionally not in the residual
    for k in range(sim.nw):
        if sim.c_rate[k] and sim.c_open[k]:
            J[3 * n + k, 3 * n + k] -= -1e-6 * max(abs(sim.c_target[k]), 1.0)

    scale = np.maximum(np.abs(J).max(axis=1, keepdims=True), 1e-12)
    err = np.abs(J - Jfd) / scale
    assert err.max() < 1e-5, "max relative Jacobian error %.3e" % err.max()
