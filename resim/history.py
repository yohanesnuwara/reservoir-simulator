"""Production history: reading data, building history / forecast schedules,
and assembling the observation vector used for history matching.

Production file format (CSV, long format, one row per well per period):

    date,well,oil_rate,water_rate,gas_rate,water_inj_rate,gas_inj_rate,bhp
    2019-01-31,P1,1520,3,1150,,,
    2019-01-31,I1,,,,2000,,

* `date` is the END of the period; the rates are the AVERAGE daily rates over
  the period that started at the previous date (or at `start_date`).
* Only `date`, `well` and the columns you actually have are required.
  Empty cells mean "not measured".  A well without a row in a period is shut.
* Units follow the config: field (STB/d, Mscf/d, psia) or metric (Sm3/d, bar).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulator import ReportStep
from .wells import Control

COLUMNS = ("oil_rate", "water_rate", "gas_rate", "water_inj_rate", "gas_inj_rate", "bhp")
UNIT_OF = {"oil_rate": "oil_rate", "water_rate": "water_rate", "gas_rate": "gas_rate",
           "water_inj_rate": "water_rate", "gas_inj_rate": "gas_rate", "bhp": "pressure",
           "liquid_rate": "liquid_rate"}
SIM_KEY = {"oil_rate": "oil_rate", "water_rate": "water_rate", "gas_rate": "gas_rate",
           "water_inj_rate": "water_inj", "gas_inj_rate": "gas_inj", "bhp": "bhp"}
MODE_UNIT = {"orat": "oil_rate", "wrat": "water_rate", "grat": "gas_rate", "lrat": "liquid_rate"}


@dataclass
class HistoryData:
    start: pd.Timestamp
    dates: list            # period end dates (Timestamps)
    t: np.ndarray          # days since start at each period end
    wells: list            # well names present in the file
    data: dict             # (well, column) -> ndarray (n_periods,) internal units, NaN = no data
    present: dict          # well -> bool array (n_periods,) well has a row in the period

    @property
    def n(self):
        return len(self.dates)


def read_history(path, units, start_date):
    df = pd.read_csv(path, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" not in df or "well" not in df:
        raise ValueError("Production file needs at least 'date' and 'well' columns")
    df["date"] = pd.to_datetime(df["date"])
    df["well"] = df["well"].astype(str).str.strip()
    start = pd.Timestamp(start_date)
    dates = sorted(df["date"].unique())
    if pd.Timestamp(dates[0]) <= start:
        raise ValueError("start_date (%s) must be before the first production date" % start.date())
    t = np.array([(pd.Timestamp(d) - start).days for d in dates], float)
    wells = list(dict.fromkeys(df["well"]))
    didx = {pd.Timestamp(d): k for k, d in enumerate(dates)}
    data, present = {}, {}
    for w in wells:
        present[w] = np.zeros(len(dates), bool)
        for c in COLUMNS:
            data[(w, c)] = np.full(len(dates), np.nan)
    for row in df.itertuples(index=False):
        k = didx[pd.Timestamp(row.date)]
        w = row.well
        present[w][k] = True
        for c in COLUMNS:
            if c in df.columns:
                v = getattr(row, c)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    data[(w, c)][k] = units.to_internal(float(v), UNIT_OF[c])
    return HistoryData(start=start, dates=[pd.Timestamp(d) for d in dates], t=t, wells=wells,
                       data=data, present=present)


def _num(d, w, c, k):
    v = d.data.get((w, c))
    if v is None:
        return 0.0
    v = v[k]
    return 0.0 if np.isnan(v) else float(v)


def history_controls(model, hist, hcfg):
    """Per-period well controls that reproduce the historical production."""
    u = model.units
    mode_default = str(hcfg.get("control", "lrat")).lower()
    per_well = {k: str(v).lower() for k, v in (hcfg.get("well_controls") or {}).items()}
    bhp_min = u.to_internal(float(hcfg.get("bhp_min", 14.7 if u.system == "field" else 1.0)), "pressure")
    bhp_max = u.to_internal(float(hcfg.get("injector_bhp_max", 1e5 if u.system == "field" else 7000)), "pressure")
    steps = []
    for k in range(hist.n):
        ctl = {}
        for w in model.wells:
            name = w.name
            if name not in hist.present or not hist.present[name][k]:
                ctl[name] = Control(open=False)
                continue
            if w.is_producer:
                mode = per_well.get(name, mode_default)
                qo, qw, qg = (_num(hist, name, c, k) for c in ("oil_rate", "water_rate", "gas_rate"))
                if mode == "bhp":
                    b = hist.data[(name, "bhp")][k]
                    if np.isnan(b):
                        raise ValueError("Well %s has history control 'bhp' but no bhp at %s" % (name, hist.dates[k].date()))
                    ctl[name] = Control("bhp", float(b))
                    continue
                target = {"orat": qo, "wrat": qw, "grat": qg, "lrat": qo + qw}[mode]
                ctl[name] = Control(mode, target, bhp_min, open=target > 0)
            else:
                col = "gas_inj_rate" if w.fluid == "gas" else "water_inj_rate"
                q = _num(hist, name, col, k)
                ctl[name] = Control("rate", q, bhp_max, open=q > 0)
        steps.append(ReportStep(t_end=float(hist.t[k]), controls=ctl, forecast=False))
    return steps


def forecast_schedule(model, hist, fcfg, t_start, hcfg=None):
    """Forecast report steps.  Targets 'last' reuse the average of the last
    `last_periods` historical periods of each well."""
    u = model.units
    years = float(fcfg.get("years", 10))
    step = float(fcfg.get("step_days", 365.25 / 4))
    n_last = int(fcfg.get("last_periods", 3))
    pc = dict(fcfg.get("producer_control", {"mode": "lrat", "target": "last"}) or {})
    ic = dict(fcfg.get("injector_control", {"mode": "rate", "target": "last"}) or {})
    overrides = fcfg.get("wells", {}) or {}
    hist_mode = {k: str(v).lower() for k, v in ((hcfg or {}).get("well_controls") or {}).items()}
    hist_default = str((hcfg or {}).get("control", "lrat")).lower()

    def last_avg(name, cols):
        if hist is None or name not in hist.present:
            return 0.0
        vals = []
        for k in range(hist.n - 1, -1, -1):
            if hist.present[name][k]:
                vals.append(sum(_num(hist, name, c, k) for c in cols))
            if len(vals) >= n_last:
                break
        return float(np.mean(vals)) if vals else 0.0

    controls = {}
    for w in model.wells:
        spec = dict(pc if w.is_producer else ic)
        spec.update(overrides.get(w.name, {}) or {})
        if str(spec.get("status", "open")).lower() == "shut":
            controls[w.name] = Control(open=False)
            continue
        mode = str(spec.get("mode", "lrat" if w.is_producer else "rate")).lower()
        if mode == "same":
            mode = hist_mode.get(w.name, hist_default) if w.is_producer else "rate"
        tgt = spec.get("target", "last")
        if mode == "bhp":
            controls[w.name] = Control("bhp", u.to_internal(float(tgt), "pressure"))
            continue
        if w.is_producer:
            cols = {"orat": ["oil_rate"], "wrat": ["water_rate"], "grat": ["gas_rate"],
                    "lrat": ["oil_rate", "water_rate"]}[mode]
            unit = MODE_UNIT[mode]
            lim = spec.get("bhp_min", (hcfg or {}).get("bhp_min"))
            lim = u.to_internal(float(lim), "pressure") if lim is not None else None
        else:
            cols = ["gas_inj_rate" if w.fluid == "gas" else "water_inj_rate"]
            unit = "gas_rate" if w.fluid == "gas" else "water_rate"
            lim = spec.get("bhp_max", (hcfg or {}).get("injector_bhp_max"))
            lim = u.to_internal(float(lim), "pressure") if lim is not None else None
        target = last_avg(w.name, cols) if str(tgt).lower() == "last" else u.to_internal(float(tgt), unit)
        controls[w.name] = Control(mode, target, lim, open=target > 0)

    n = int(np.ceil(years * 365.25 / step - 1e-9))
    steps = [ReportStep(t_end=t_start + step * (k + 1), controls=controls, forecast=True) for k in range(n)]

    econ = {}
    el = fcfg.get("economic_limits", {}) or {}
    if el.get("min_oil_rate") is not None:
        econ["min_oil_rate"] = u.to_internal(float(el["min_oil_rate"]), "oil_rate")
    if el.get("min_gas_rate") is not None:
        econ["min_gas_rate"] = u.to_internal(float(el["min_gas_rate"]), "gas_rate")
    if el.get("max_water_cut") is not None:
        econ["max_water_cut"] = float(el["max_water_cut"])
    if el.get("max_wgr") is not None:     # water-gas ratio, in user units STB/Mscf or Sm3/Sm3
        econ["max_wgr"] = u.to_internal(float(el["max_wgr"]), "water_rate") / u.to_internal(1.0, "gas_rate")
    return steps, econ


# ------------------------------------------------------------ observations
@dataclass
class Observations:
    values: np.ndarray       # observed data (internal units)
    sigma: np.ndarray        # standard deviation of the measurement error
    well: list               # well name; for a pressure point, the point's name
    quantity: list           # a history column, or 'pressure_point' / 'depletion_point'
    period: np.ndarray       # period index into the history dates
    probe: np.ndarray = None  # pressure points: index into the run's probe cells (-1 for well data)

    @property
    def n(self):
        return self.values.size

    def extract(self, wells_result, res=None):
        """Simulated counterpart of each observation from a results 'wells' dict (and, for pressure points, the
        run's Results with its probe pressures)."""
        out = np.empty(self.n)
        for i in range(self.n):
            q = self.quantity[i]
            if q in POINT_KINDS:
                if res is None or not res.probes:
                    raise ValueError("pressure points need the run's probe pressures (history.pressure_points)")
                p = float(res.probes[self.period[i]][self.probe[i]])
                v = p if q == "pressure_point" else float(res.probe0[self.probe[i]]) - p
            else:
                v = wells_result[self.well[i]][SIM_KEY[q]][self.period[i]]
            out[i] = 0.0 if not np.isfinite(v) else v
        return out


POINT_KINDS = ("pressure_point", "depletion_point")


def pressure_points(model, hcfg):
    """history.pressure_points: formation-test pressures to match, each
        {name, date, i, j, k (1-based grid cell), pressure | depletion, sigma}
    pressure: the measured pressure; depletion: the initial pressure of the cell minus the measured one (for tests
    reported as depletion). Returns [(name, date, active cell, kind, value, sigma)] in internal units."""
    u, g = model.units, model.grid
    out = []
    for n, pt in enumerate(hcfg.get("pressure_points", []) or []):
        name = str(pt.get("name", "point %d" % (n + 1)))
        try:
            i, j, k = int(pt["i"]) - 1, int(pt["j"]) - 1, int(pt["k"]) - 1
        except KeyError as e:
            raise ValueError("history.pressure_points %s: needs i, j and k" % name) from e
        if not (0 <= i < g.nx and 0 <= j < g.ny and 0 <= k < g.nz):
            raise ValueError("history.pressure_points %s: cell (%d, %d, %d) outside the grid" % (name, i + 1, j + 1, k + 1))
        c = g.index(i, j, k)
        if c < 0:
            raise ValueError("history.pressure_points %s: cell (%d, %d, %d) is inactive" % (name, i + 1, j + 1, k + 1))
        if ("pressure" in pt) == ("depletion" in pt):
            raise ValueError("history.pressure_points %s: give one of pressure or depletion" % name)
        kind = "pressure_point" if "pressure" in pt else "depletion_point"
        val = u.to_internal(float(pt["pressure" if kind == "pressure_point" else "depletion"]), "pressure")
        sig = u.to_internal(float(pt.get("sigma", 3.0)), "pressure")
        out.append((name, pd.Timestamp(str(pt["date"])), c, kind, val, sig))
    return out


def build_observations(model, hist, hcfg):
    u = model.units
    match = hcfg.get("match", ["oil_rate", "water_rate", "gas_rate"])
    errs = hcfg.get("errors", {}) or {}
    default_err = {"oil_rate": (0.05, 5.0), "water_rate": (0.10, 5.0), "gas_rate": (0.10, 50.0),
                   "water_inj_rate": (0.05, 10.0), "gas_inj_rate": (0.05, 50.0), "bhp": (0.0, 50.0)}
    if u.system == "metric":
        default_err = {"oil_rate": (0.05, 1.0), "water_rate": (0.10, 1.0), "gas_rate": (0.10, 1000.0),
                       "water_inj_rate": (0.05, 2.0), "gas_inj_rate": (0.05, 1000.0), "bhp": (0.0, 3.0)}
    well_names = {w.name for w in model.wells}
    # Errors in monthly production data are correlated in time and the model is never
    # perfect; treating hundreds of points as independent makes the ensemble
    # over-confident.  `inflation` multiplies every sigma (a factor of sqrt(k) treats
    # k consecutive periods as one independent datum); `thin` keeps every n-th period.
    inflation = float(errs.get("inflation", 1.0))
    thin = max(1, int(hcfg.get("thin", 1)))
    vals, sig, wl, ql, pl = [], [], [], [], []
    for q in match:
        if q not in COLUMNS:
            raise ValueError("history.match: unknown quantity %r (use %s)" % (q, ", ".join(COLUMNS)))
        rel, ab = default_err[q]
        e = errs.get(q, {}) or {}
        if not isinstance(e, dict):
            e = {}
        rel = float(e.get("rel", rel))
        ab = u.to_internal(float(e.get("abs", ab)), UNIT_OF[q])
        per_well = e.get("wells", {}) or {}
        unknown = sorted(set(per_well) - well_names)
        if unknown:
            raise ValueError("history.errors.%s.wells: unknown well(s) %s" % (q, ", ".join(unknown)))
        for w in hist.wells:
            if w not in well_names:
                continue
            arr = hist.data[(w, q)]
            # per-well error, e.g. a tighter water error at the wells that make water
            pw = per_well.get(w, {}) or {}
            rel_w = float(pw.get("rel", rel))
            ab_w = u.to_internal(float(pw["abs"]), UNIT_OF[q]) if "abs" in pw else ab
            for k in range(thin - 1, hist.n, thin):
                if hist.present[w][k] and np.isfinite(arr[k]):
                    vals.append(arr[k])
                    sig.append(inflation * max(rel_w * abs(arr[k]), ab_w))
                    wl.append(w)
                    ql.append(q)
                    pl.append(k)
    probe = [-1] * len(vals)
    # formation-test pressures: the period whose end is the first on or after the test date; their sigma is used
    # as given (each is one independent measurement, so no inflation)
    for m, (name, date, _c, kind, val, sg) in enumerate(pressure_points(model, hcfg)):
        k = int(np.searchsorted(np.array([d.value for d in hist.dates]), date.value))
        if k >= hist.n:
            raise ValueError("history.pressure_points %s: date %s after the history" % (name, date.date()))
        vals.append(val)
        sig.append(sg)
        wl.append(name)
        ql.append(kind)
        pl.append(k)
        probe.append(m)
    if not vals:
        raise ValueError("No observations to match: check history.match and the production file")
    return Observations(np.array(vals), np.array(sig), wl, ql, np.array(pl, int), np.array(probe, int))
