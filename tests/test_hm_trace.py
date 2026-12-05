"""A history match keeps its full trace: parameters, per-member misfit and simulated well series at every stage."""
import numpy as np
import pandas as pd

from resim.esmda import Parameter, history_match, write_trace
from resim.history import HistoryData, build_observations
from resim.model import build_model
from resim.simulator import ReportStep
from resim.wells import Control
from test_active_cells import gas_cfg


def test_history_match_writes_its_trace(tmp_path):
    cfg = gas_cfg(3, 0.9)
    cfg["history"] = {"control": "grat", "match": ["bhp"], "errors": {"bhp": {"abs": 1.0}}}
    cfg["forecast"] = {"years": 1, "step_days": 91.3125}
    rates = np.array([3e5, 3e5, 2e5, 2e5, 1e5, 1e5])
    t = 30.0 * np.arange(1, rates.size + 1)
    truth = dict(cfg, grid=dict(cfg["grid"], perm_multiplier=0.5))
    m = build_model(truth)
    res = m.simulator().run([ReportStep(t_end=float(tt), controls={"G": Control("grat", q, 20.0)})
                             for tt, q in zip(t, rates)])
    start = pd.Timestamp("2020-01-01")
    hist = HistoryData(start=start, dates=[start + pd.Timedelta(days=float(x)) for x in t], t=t, wells=["G"],
                       data={("G", "gas_rate"): rates, ("G", "oil_rate"): np.zeros(t.size),
                             ("G", "water_rate"): np.zeros(t.size), ("G", "bhp"): np.asarray(res.wells["G"]["bhp"])},
                       present={"G": np.ones(t.size, bool)})
    obs = build_observations(m, hist, cfg["history"])
    params = [Parameter({"name": "k mult", "path": "grid.perm_multiplier", "prior": "loguniform",
                         "min": 0.2, "max": 2.0})]
    hm = history_match(cfg, hist, obs, params, ne=8, alphas=[2.0, 2.0], seed=3, n_workers=1, log=lambda *a: None)
    write_trace(hm, hist, str(tmp_path))
    z = np.load(tmp_path / "hm_trace.npz")
    assert list(z["stages"]) == ["prior", "after update 1", "after update 2"]
    assert z["X"].shape == (3, 1, 8) and z["misfit"].shape == (3, 8)
    assert z["series"].shape == (3, 4, 8, 1, t.size)                  # stage, quantity, member, well, period
    assert z["D"].shape == (3, obs.n, 8)
    assert np.nanmedian(z["misfit"][-1]) < np.nanmedian(z["misfit"][0])
    bhp = list(z["quantities"]).index("bhp")
    assert np.allclose(z["hist_series"][bhp, 0], res.wells["G"]["bhp"])
    mm = pd.read_csv(tmp_path / "misfit_by_member.csv")
    assert len(mm) == 24 and "G bhp" in mm.columns
    pi = pd.read_csv(tmp_path / "parameters_by_iteration.csv")
    assert len(pi) == 24 and "k mult" in pi.columns
