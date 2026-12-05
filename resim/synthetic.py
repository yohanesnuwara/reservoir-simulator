"""Generate a synthetic production history from a 'truth' model.

The truth model is the config with every history_match parameter set to its
`truth` value.  Wells are operated as described in an operations YAML file,
the truth model is simulated month by month, and the resulting monthly rates
are written to a production CSV with random measurement noise added.  This is
how the example data sets were made, and it is a good way to test whether the
history match recovers known parameters.
"""
import os

import numpy as np
import pandas as pd
import yaml

from .config import load_config, with_parameters
from .model import build_model
from .simulator import ReportStep
from .wells import Control


def make_synthetic_history(config_path, ops_path, out=None, log=print):
    cfg = load_config(config_path)
    with open(ops_path) as f:
        ops = yaml.safe_load(f)
    truth = {p["path"]: p["truth"] for p in (cfg.get("history_match", {}) or {}).get("parameters", [])
             if p.get("truth") is not None}
    tcfg = with_parameters(cfg, truth)
    model = build_model(tcfg)
    u = model.units
    start = pd.Timestamp(cfg["start_date"])
    months = int(ops["months"])
    dates = [start + pd.offsets.MonthEnd(k + 1) for k in range(months)]
    t_end = np.array([(d - start).days for d in dates], float)

    steps = []
    for k in range(months):
        m = k + 1
        ctl = {}
        for w in model.wells:
            o = ops["wells"].get(w.name)
            if o is None or m < int(o.get("start", 1)) or m in set(o.get("downtime", []) or []) \
                    or m > int(o.get("stop", 10 ** 9)):
                ctl[w.name] = Control(open=False)
                continue
            rate = float(o["rate"])
            for (m0, r) in (o.get("rate_changes") or {}).items():
                if m >= int(m0):
                    rate = float(r)
            if w.is_producer:
                mode = str(o.get("control", "lrat")).lower()
                unit = {"orat": "oil_rate", "wrat": "water_rate", "grat": "gas_rate", "lrat": "liquid_rate"}[mode]
                ctl[w.name] = Control(mode, u.to_internal(rate, unit), u.to_internal(float(o["bhp_min"]), "pressure"))
            else:
                unit = "gas_rate" if w.fluid == "gas" else "water_rate"
                ctl[w.name] = Control("rate", u.to_internal(rate, unit), u.to_internal(float(o["bhp_max"]), "pressure"))
        steps.append(ReportStep(t_end=float(t_end[k]), controls=ctl))
    log("Simulating the truth model for %d months ..." % months)
    res = model.simulator().run(steps)

    rng = np.random.default_rng(int(ops.get("seed", 1)))
    noise = ops.get("noise", {}) or {}
    record = ops.get("record", ["oil_rate", "water_rate", "gas_rate"])
    rows = []
    for w in model.wells:
        d = res.wells[w.name]
        for k in range(months):
            if not d["open"][k]:
                continue
            row = {"date": dates[k].date().isoformat(), "well": w.name}
            if w.is_producer:
                for q, unit, key in (("oil_rate", "oil_rate", "oil_rate"), ("water_rate", "water_rate", "water_rate"),
                                     ("gas_rate", "gas_rate", "gas_rate"), ("bhp", "pressure", "bhp")):
                    if q in record:
                        v = u.from_internal(float(d[key][k]), unit)
                        v *= 1.0 + float(noise.get(q, 0.0)) * rng.standard_normal()
                        row[q] = max(v, 0.0)
            else:
                q = "gas_inj_rate" if w.fluid == "gas" else "water_inj_rate"
                key = "gas_inj" if w.fluid == "gas" else "water_inj"
                row[q] = u.from_internal(float(d[key][k]), "gas_rate" if w.fluid == "gas" else "water_rate")
                if "bhp" in record:
                    row["bhp"] = u.from_internal(float(d["bhp"][k]), "pressure") * (1 + float(noise.get("bhp", 0)) * rng.standard_normal())
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["date", "well"])
    out = out or os.path.join(cfg["_base_dir"], (cfg.get("history", {}) or {}).get("file", "production_history.csv"))
    df.to_csv(out, index=False, float_format="%.2f")
    log("Wrote %d rows to %s" % (len(df), out))
    return out
