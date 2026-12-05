"""Export of a run's well inflow for engineering_toolbox (the production profile and the pipe network).

`well_inflow.json` is a table of records in the toolbox's table:1.0 format: one row per producer per report step,
every numeric column with its quantity and unit, so that the toolbox converts it with its own unit rules
(engineering_toolbox.common.documents.table_rows). The values are the simulator's internal metric units, which need no
conversion here.

Per row:
  * date, duration: the end of the report step and its length;
  * oil_rate, water_rate, gas_rate: standard rates averaged over the step (as in well_results.csv), for the yearly
    production profile;
  * bottomhole_pressure, well_block_pressure, productivity_index, reservoir_rate and the flowing_* rates: the well's
    inflow at the end of the step (Simulator.well_inflow): q_res = J (p_wb - bhp), with the standard rates that q_res
    carries. These give the pipe network its inflow;
  * temperature: the reservoir temperature (the PVT temperature);
  * open: whether the well was open in the step.

Standard volumes are the simulator's sm3; the table declares them at 15 degC and 1.01325 bara (the toolbox's
standard_15C_ISO basis). A FIELD-units run's STB and scf are at 60 degF; converted to sm3 by the factors in units.py
they are read on that basis too (about 0.2 % apart for gas).
"""
import json
import math

import numpy as np
import pandas as pd

FORMAT = "table:1.0"

COLUMNS = {
    "date": {"description": "End of the report step (YYYY-MM-DD)."},
    "well": {"description": "Well name in the simulation."},
    "duration": {"quantity": "time", "unit": "d", "description": "Length of the report step."},
    "oil_rate": {"quantity": "standard_volume_flow", "unit": "Sm3/d", "description": "Oil, averaged over the step."},
    "water_rate": {"quantity": "standard_volume_flow", "unit": "Sm3/d", "description": "Water, averaged over the step."},
    "gas_rate": {"quantity": "standard_volume_flow", "unit": "Sm3/d",
                 "description": "Gas (free and solution), averaged over the step."},
    "bottomhole_pressure": {"quantity": "pressure", "unit": "bar(a)",
                            "description": "At the well's reference depth, end of the step; empty when shut."},
    "well_block_pressure": {"quantity": "pressure", "unit": "bar(a)",
                            "description": "Perforation cell pressures referred to the reference depth, weighted by "
                                           "WI x total mobility, end of the step."},
    "productivity_index": {"quantity": "productivity_index", "unit": "m3/(d*bar)",
                           "description": "Reservoir m3/d of the whole stream per bar of drawdown below "
                                          "well_block_pressure, end of the step."},
    "reservoir_rate": {"quantity": "volume_flow", "unit": "m3/d",
                       "description": "Reservoir volume rate at the end of the step (0 when shut)."},
    "flowing_oil_rate": {"quantity": "standard_volume_flow", "unit": "Sm3/d",
                         "description": "Oil at the end of the step, from the same state as reservoir_rate."},
    "flowing_water_rate": {"quantity": "standard_volume_flow", "unit": "Sm3/d",
                           "description": "Water at the end of the step."},
    "flowing_gas_rate": {"quantity": "standard_volume_flow", "unit": "Sm3/d",
                         "description": "Gas at the end of the step."},
    "temperature": {"quantity": "temperature", "unit": "degC",
                    "description": "Reservoir temperature (pvt.temperature); empty when the PVT tables do not give it."},
    "open": {"description": "True when the well was open in the step."},
}


def _number(v):
    v = float(v)
    return None if math.isnan(v) else v


def well_inflow_table(res, model, start, name):
    """The table:1.0 document of a run's producers (see the module text)."""
    t = np.asarray(res.t, float)
    duration = np.diff(np.concatenate([[0.0], t]))
    dates = [d.date().isoformat() for d in pd.to_datetime(start) + pd.to_timedelta(t, unit="D")]
    t_cfg = (model.cfg.get("pvt") or {}).get("temperature")  # tabulated PVT may not give one: the column is empty
    temperature = model.units.to_internal(float(t_cfg), "temperature") if t_cfg is not None else None
    rows = []
    for w in model.wells:
        if not w.is_producer:
            continue
        d = res.wells[w.name]
        for k in range(len(t)):
            rows.append({
                "date": dates[k], "well": w.name, "duration": float(duration[k]),
                "oil_rate": _number(d["oil_rate"][k]), "water_rate": _number(d["water_rate"][k]),
                "gas_rate": _number(d["gas_rate"][k]),
                "bottomhole_pressure": _number(d["bhp"][k]) if d["open"][k] else None,
                "well_block_pressure": _number(d["well_block_pressure"][k]),
                "productivity_index": _number(d["productivity_index"][k]),
                "reservoir_rate": _number(d["reservoir_rate"][k]),
                "flowing_oil_rate": _number(d["flowing_oil_rate"][k]),
                "flowing_water_rate": _number(d["flowing_water_rate"][k]),
                "flowing_gas_rate": _number(d["flowing_gas_rate"][k]),
                "temperature": temperature, "open": bool(d["open"][k]),
            })
    return {
        "title": f"{name}: well inflow per report step",
        "description": "Producers' step-average rates and end-of-step inflow (q_res = J (p_wb - bhp)) from a resim "
                       "run, for the engineering_toolbox production profile and pipe network.",
        "source": {"standard": "resim (simulation3d) run", "note": "Simulated, not measured. See resim/export.py."},
        "columns": COLUMNS,
        "rows": rows,
    }


def write_well_inflow(res, model, start, name, path):
    with open(path, "w") as f:
        json.dump(well_inflow_table(res, model, start, name), f, indent=1)
