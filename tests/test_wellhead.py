"""The wellhead tubing relation (resim/wellhead.py): fitted to made-up measured days, inverted, applied to an inflow."""
import json

import numpy as np
import pandas as pd

from resim.wellhead import apply_to_inflow, fit, invert, run


def days(a, b, c=0.0, n=400, seed=1, noise=0.0):
    rng = np.random.default_rng(seed)
    pwh = np.linspace(200.0, 60.0, n) + rng.normal(0, noise, n)
    qg = rng.uniform(0.5, 3.0, n)                       # 1e6 Sm3/d
    lgr = rng.uniform(50.0, 400.0, n)                   # Sm3 per 1e6 Sm3
    # p_bh from p_bh^2 - c lgr p_bh - (a pwh^2 + b qg^2) = 0
    k = a * pwh ** 2 + b * qg ** 2
    pbh = (c * lgr + np.sqrt((c * lgr) ** 2 + 4 * k)) / 2
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n).astype(str), "well": "W", "hours": 24.0,
                         "gas_rate": qg * 1e6, "oil_rate": lgr * qg * 0.5, "water_rate": lgr * qg * 0.5,
                         "bhp": pbh, "whp": pwh})


def test_a_gas_well_is_fitted_exactly():
    f = fit(days(1.45, 500.0))["W"]
    assert f["form"] in ("gas", "gas_liquid")
    a, b = f["coefficients"][:2]
    assert abs(a - 1.45) < 1e-6 and abs(b - 500.0) < 1e-3
    assert f["rms_all"] < 1e-6
    assert abs(f["s"] - np.log(1.45)) < 1e-6


def test_a_liquid_term_is_found_and_chosen():
    f = fit(days(1.3, 300.0, c=0.2, noise=0.0))["W"]
    assert f["form"] == "gas_liquid"
    assert abs(f["coefficients"][2] - 0.2) < 1e-6


def test_negative_friction_is_dropped():
    d = days(1.5, 0.0, n=200, noise=0.5)
    f = fit(d)["W"]
    assert all(v >= 0 for v in f["coefficients"][1:])


def test_invert_and_cannot_lift():
    c = np.array([1.5, 1000.0])
    assert abs(invert(c, np.sqrt(1.5 * 100.0 ** 2 + 1000.0 * 2.0 ** 2), 2.0, 0.0) - 100.0) < 1e-9
    assert np.isnan(invert(c, 30.0, 2.0, 0.0))  # 30^2 < 1000 * 2^2: no wellhead pressure delivers 2e6 Sm3/d


def test_apply_to_inflow_flags_rows():
    fits = fit(days(1.45, 500.0))
    doc = {"title": "t", "source": {"standard": "test"}, "columns": {"well": {}},
           "rows": [{"well": "W", "open": True, "bottomhole_pressure": 250.0, "gas_rate": 2e6, "oil_rate": 0.0,
                     "water_rate": 0.0},
                    {"well": "W", "open": True, "bottomhole_pressure": 30.0, "gas_rate": 2e6, "oil_rate": 0.0,
                     "water_rate": 0.0},
                    {"well": "W", "open": True, "bottomhole_pressure": 40.0, "gas_rate": 0.1e6, "oil_rate": 0.0,
                     "water_rate": 0.0},
                    {"well": "X", "open": True, "bottomhole_pressure": 200.0, "gas_rate": 1e6}]}
    out = apply_to_inflow(doc, fits)
    r = out["rows"]
    assert r[0]["wellhead_flag"] == "" and abs(r[0]["wellhead_pressure"] - np.sqrt((250 ** 2 - 500 * 4) / 1.45)) < 1e-6
    assert r[1]["wellhead_flag"] == "cannot_lift" and r[1]["wellhead_pressure"] is None
    assert r[2]["wellhead_flag"] == "extrapolated"
    assert r[3]["wellhead_flag"] == "no_fit"
    assert out["columns"]["wellhead_pressure"]["unit"] == "bar(a)"
    assert "wellhead_pressure" not in doc["columns"]  # the input is not changed


def test_run_writes_the_plot(tmp_path):
    d = days(1.45, 500.0)
    d.to_csv(tmp_path / "days.csv", index=False)
    rows = [{"date": f"2021-{m:02d}-28", "well": "W", "duration": 30.0, "open": True, "bottomhole_pressure": p,
             "gas_rate": 2e6, "oil_rate": 0.0, "water_rate": 0.0} for m, p in ((1, 250.0), (6, 200.0), (12, 30.0))]
    (tmp_path / "well_inflow.json").write_text(json.dumps({"title": "t", "columns": {}, "rows": rows}))
    run(tmp_path / "days.csv", tmp_path / "well_inflow.json", log=lambda *a: None)
    for name in ("well_inflow_wellhead.json", "wellhead_fit.json", "wellhead.png"):
        assert (tmp_path / name).stat().st_size > 0
