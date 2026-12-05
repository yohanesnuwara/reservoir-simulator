"""One run of a case over its production history, keeping what a results page needs.

    python run.py run CONFIG [--set path=value ...] [--out DIR]

Writes into DIR (default: results/ beside the config):
  maps.npz      cell pressure and water and gas saturation at every report step, and the initial state, on the full
                nx * ny * nz grid (NaN in inactive cells): t, dates, p, sw, sg, p0, sw0, sg0, pv0, active, nx, ny, nz
  wells.csv     simulated and historical gas, oil and water rate and BHP per well and report step
  summary.json  run statistics, the final field state, the field series and the misfit per well and quantity:
                RMS of (sim - obs) / max(rel |obs|, abs) with the config's history.errors (inflation not applied)
"""
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd

from .config import load_config, set_by_path
from .history import history_controls, read_history
from .model import build_model

QUANTITIES = (("gas_rate", "gas_rate"), ("oil_rate", "oil_rate"), ("water_rate", "water_rate"), ("bhp", "bhp"))


def run_and_save(config, overrides=(), out=None, log=print):
    """Run the case at config (path) with path=value overrides; write maps.npz, wells.csv and summary.json into out.
    Returns the summary."""
    cfg = load_config(config)
    for kv in overrides:
        k, v = kv.split("=", 1)
        set_by_path(cfg, k, float(v))
    out = pathlib.Path(out) if out else pathlib.Path(config).resolve().parent / "results"
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg)
    hcfg = cfg["history"]
    hist = read_history(os.path.join(cfg["_base_dir"], hcfg["file"]), model.units, pd.Timestamp(str(cfg["start_date"])))
    steps = history_controls(model, hist, hcfg)
    sim = model.simulator(store_maps=True)
    t0 = time.time()
    res = sim.run(steps)
    res.finalize()
    wall = time.time() - t0
    g = model.grid
    init = res.maps[0]                               # the initial state is the first snapshot
    maps = res.maps[1:]
    full = lambda v: g.to_full(v).astype(np.float32)  # noqa: E731
    np.savez_compressed(out / "maps.npz", t=np.array([m["t"] for m in maps]),
                        dates=np.array([str(d.date()) for d in hist.dates]),
                        p=np.array([full(m["p"]) for m in maps]), sw=np.array([full(m["sw"]) for m in maps]),
                        sg=np.array([full(m["sg"]) for m in maps]),
                        p0=full(init["p"]), sw0=full(init["sw"]), sg0=full(init["sg"]), pv0=full(g.pv0),
                        active=g.active, nx=g.nx, ny=g.ny, nz=g.nz)

    rows, mis = [], {}
    err = hcfg.get("errors", {})
    for w in res.well_names:
        r = res.wells[w]
        for k in range(hist.n):
            row = {"date": str(hist.dates[k].date()), "well": w}
            for q, key in QUANTITIES:
                row["sim_" + q] = float(r[key][k])
                h = hist.data.get((w, key))
                row["hist_" + q] = (float(h[k]) if h is not None and hist.present.get(w, np.zeros(hist.n, bool))[k]
                                    else np.nan)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "wells.csv", index=False, float_format="%.4g")
    for w in res.well_names:
        d = df[df.well == w]
        mis[w] = {}
        for q, _ in QUANTITIES:
            e = err.get(q, {})
            h, s = d["hist_" + q].to_numpy(), d["sim_" + q].to_numpy()
            ok = np.isfinite(h) & np.isfinite(s) & ((h > 0) if q != "bhp" else True)
            if not ok.any():
                continue
            sig = np.maximum(float(e.get("rel", 0)) * np.abs(h[ok]), float(e.get("abs", 1)))
            mis[w][q] = {"n": int(ok.sum()), "rms_norm": float(np.sqrt(np.mean(((s[ok] - h[ok]) / sig) ** 2))),
                         "mean_error": float(np.mean(s[ok] - h[ok]))}
    f = res.field
    summary = {"config": str(config), "overrides": list(overrides), "wall_s": round(wall, 1), "stats": res.stats,
               "cells": int(g.n_total), "active_cells": int(g.n), "periods": int(hist.n),
               "final": {"date": str(hist.dates[-1].date()), "pressure_pv_bara": float(f["pressure_pv"][-1]),
                         "cum_gas_GSm3": float(f["cum_gas"][-1]) / 1e9, "cum_oil_MSm3": float(f["cum_oil"][-1]) / 1e6,
                         "cum_water_MSm3": float(f["cum_water"][-1]) / 1e6,
                         "aquifer_influx_MRm3": float(f["aquifer_influx"][-1]) / 1e6},
               "field": {k: [float(v) for v in f[k]] for k in ("pressure_pv", "aquifer_influx", "cum_gas", "gip_free")},
               "misfit": mis}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log("ran %d periods in %.1f s: %s" % (hist.n, wall, res.stats))
    for w, m in mis.items():
        log("  %-4s " % w + "  ".join("%s %.2f" % (q, v["rms_norm"]) for q, v in m.items()))
    log("wrote %s" % out)
    return summary
