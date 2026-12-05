"""The case tools: make-case (overlay merge), run (one run kept for a results page), diagnose (a history-match
round) and cvd-check (one-cell depletion against a CVD)."""
import json
import os

import numpy as np
import yaml

from resim.case import run_and_save
from resim.config import make_case, merge
from resim.cvd_check import cvd_check
from resim.diagnostics import diagnose_history_match
from test_vaporized_oil import P_DEW, rv_sat, write_tables

HERE = os.path.dirname(os.path.abspath(__file__))
GAS_EXAMPLE = os.path.join(HERE, "..", "examples", "gas_reservoir", "config.yaml")


def test_merge_replaces_lists_and_values_and_merges_dicts():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 2, "c": {"k": 1}}
    over = {"a": {"y": [3]}, "b": 5, "d": 7}
    assert merge(base, over) == {"a": {"x": 1, "y": [3]}, "b": 5, "c": {"k": 1}, "d": 7}
    assert base["a"]["y"] == [1, 2]  # the base is not changed


def test_make_case_writes_the_merged_config(tmp_path):
    (tmp_path / "base").mkdir()
    (tmp_path / "hm1").mkdir()
    (tmp_path / "base" / "config.yaml").write_text(yaml.safe_dump({"grid": {"nx": 2, "perm_multiplier": 1.0}}))
    (tmp_path / "hm1" / "overlay.yaml").write_text("# why\ngrid:\n  perm_multiplier: 2.0\n")
    out = make_case(tmp_path / "base" / "config.yaml", tmp_path / "hm1" / "overlay.yaml")
    text = open(out).read()
    assert out == str(tmp_path / "hm1" / "config.yaml")
    assert text.startswith("# hm1: ../base/config.yaml with overlay.yaml merged in")
    assert yaml.safe_load(text) == {"grid": {"nx": 2, "perm_multiplier": 2.0}}


def test_run_and_save_writes_maps_wells_and_summary(tmp_path):
    s = run_and_save(GAS_EXAMPLE, ["grid.perm_multiplier=1.1"], tmp_path, log=lambda *a: None)
    for name in ("maps.npz", "wells.csv", "summary.json"):
        assert (tmp_path / name).is_file()
    m = np.load(tmp_path / "maps.npz")
    assert m["p"].shape[0] == s["periods"]
    assert m["p"].shape[1] == int(m["nx"]) * int(m["ny"]) * int(m["nz"])
    assert s["overrides"] == ["grid.perm_multiplier=1.1"]
    assert all("bhp" in q or "gas_rate" in q for q in s["misfit"].values())


def test_diagnose_flags_a_parameter_on_its_bound(tmp_path):
    rng = np.random.default_rng(0)
    n_obs, n_mem = 6, 20
    obs = np.full(n_obs, 100.0)
    D0 = obs[:, None] + rng.normal(0, 30, (n_obs, n_mem))
    D1 = obs[:, None] + 10.0 + rng.normal(0, 1, (n_obs, n_mem))  # biased high after the update
    X = np.stack([rng.uniform(0.1, 10, (2, n_mem)), np.vstack([np.full(n_mem, 9.99), rng.uniform(1, 9, n_mem)])])
    np.savez(tmp_path / "hm_trace.npz", stages=np.array(["prior", "after update 1"]), X=X,
             misfit=np.array([rng.uniform(5, 9, n_mem), rng.uniform(1, 2, n_mem)]), D=np.array([D0, D1]),
             obs_values=obs, obs_sigma=np.full(n_obs, 5.0), obs_well=np.array(["W"] * n_obs),
             obs_quantity=np.array(["bhp"] * n_obs), obs_period=np.arange(n_obs), param_names=np.array(["a", "b"]))
    cfg = {"history_match": {"parameters": [{"name": "a", "min": 0.1, "max": 10, "prior": "uniform"},
                                            {"name": "b", "min": 0.1, "max": 10, "prior": "uniform"}]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    text = diagnose_history_match(tmp_path / "hm_trace.npz", tmp_path / "config.yaml")
    assert "| W | bhp | 6 |" in text and "bias: sim high throughout" in text
    line_a = next(l for l in text.splitlines() if l.startswith("| a |"))
    assert "ON UPPER BOUND" in line_a and "collapsed" in line_a


def test_cvd_check_runs_on_tables(tmp_path):
    write_tables(tmp_path)
    p = np.arange(P_DEW, 20.0, -20.0)
    with open(tmp_path / "cvd.csv", "w") as f:  # a made-up EOS dropout, only to compare against
        f.write("p,liquid_dropout\n" + "".join("%g,%g\n" % (pp, 3.0 * (1 - pp / P_DEW)) for pp in p))
    (tmp_path / "summary.json").write_text(json.dumps({"dew_point_bara": P_DEW,
                                                       "surface_density_kg_m3": {"oil": 780.0, "gas": 0.8}}))
    r = cvd_check(tmp_path, plot=False)
    assert (tmp_path / "resim_cvd_check.json").is_file()
    assert r["dew_point_bara"] == P_DEW
    assert r["resim_max_dropout_pct"] > 0
    assert r["mb_error_gas_max"] < 1e-4 and r["mb_error_oil_max"] < 1e-4
    assert rv_sat(P_DEW) > rv_sat(150.0)
