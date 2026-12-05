"""ES-MDA must reproduce the exact Bayesian posterior for a linear-Gaussian problem."""
import numpy as np

from resim.esmda import DEFAULT_ALPHAS, Parameter, esmda_update
from resim.history import Observations


def test_esmda_linear_gaussian_posterior():
    rng = np.random.default_rng(0)
    npar, nd, ne = 3, 12, 4000
    G = rng.standard_normal((nd, npar))
    m_true = np.array([0.8, -0.5, 0.3])
    sigma = np.full(nd, 0.5)
    d_obs = G @ m_true + sigma * rng.standard_normal(nd)
    obs = Observations(d_obs, sigma, ["w"] * nd, ["oil_rate"] * nd, np.arange(nd))

    # analytical posterior for prior N(0, I)
    Cd_inv = np.diag(1 / sigma ** 2)
    C_post = np.linalg.inv(G.T @ Cd_inv @ G + np.eye(npar))
    m_post = C_post @ G.T @ Cd_inv @ d_obs

    Z = rng.standard_normal((npar, ne))
    for alpha in DEFAULT_ALPHAS[4]:
        Z = esmda_update(Z, G @ Z, obs, alpha, rng, svd_energy=1.0)
    assert np.allclose(Z.mean(axis=1), m_post, atol=0.03)
    assert np.allclose(np.cov(Z), C_post, atol=0.01)


def test_parameter_transforms_roundtrip():
    rng = np.random.default_rng(1)
    for spec in ({"path": "a", "prior": "uniform", "min": 0.2, "max": 0.8},
                 {"path": "b", "prior": "loguniform", "min": 0.01, "max": 100.0},
                 {"path": "c", "prior": "normal", "mean": 2.0, "sd": 0.5}):
        p = Parameter(spec)
        x = p.sample(rng, 500)
        assert np.allclose(p.from_z(p.to_z(x)), x, rtol=1e-6)
        if p.dist != "normal":
            assert x.min() >= p.lo and x.max() <= p.hi
