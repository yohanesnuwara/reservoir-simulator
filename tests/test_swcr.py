"""relperm.swcr (like ECLIPSE SWCR): the water starts to flow at Swcr, not at the connate Swc."""
import numpy as np
import pytest

from resim.relperm import RelPerm


def test_default_swcr_is_swc():
    sw = np.linspace(0.0, 1.0, 21)
    a = RelPerm(swc=0.25, sorw=0.2, krw_max=0.4, nw=2.0)
    b = RelPerm(swc=0.25, sorw=0.2, krw_max=0.4, nw=2.0, swcr=0.25)
    np.testing.assert_allclose(a.krw(sw), b.krw(sw))


def test_water_flows_from_swcr():
    r = RelPerm(swc=0.2, sorw=0.2, krw_max=0.5, nw=2.0, swcr=0.35)
    assert r.krw(np.array([0.30]))[0] == 0.0
    np.testing.assert_allclose(r.krw(np.array([0.8]))[0], 0.5)
    np.testing.assert_allclose(r.krw(np.array([0.575]))[0], 0.5 * 0.5 ** 2)
    # the other curves keep Swc as their end point
    np.testing.assert_allclose(r.krg(np.array([0.75])), RelPerm(swc=0.2, sorw=0.2, krw_max=0.5, nw=2.0).krg(np.array([0.75])))
    with pytest.raises(ValueError):
        RelPerm(swc=0.2, sorw=0.3, swcr=0.75)
