"""Wellhead flowing pressure from bottomhole pressure and rates: a tubing relation fitted per well to measured data,
for a simulator that has no tubing.

The relation is the gas well's flowing equation with an average temperature and Z factor [Katz 1959]:

    p_bh^2 = a p_wh^2 + b q_g^2                                 (gas)
    p_bh^2 = a p_wh^2 + b q_g^2 + c LGR p_bh                    (gas with liquid)

a = e^s carries the gas column between the gauge and the wellhead (s = 2 M g dH / (Z R T)), b the friction
(C (e^s - 1) in the source), and the third term, an INTERPRETATION not in the source, the extra hydrostatic head of
produced liquid, taken in proportion to the liquid-gas ratio LGR = (q_o + q_w) / q_g and to the pressure. Pressures
in bar(a), q_g in 1e6 Sm3/d, LGR in Sm3 per 1e6 Sm3.

Each well is fitted by least squares on its measured days (full flowing days, BHP above WHP), b and c kept >= 0 (a
negative one is dropped and the rest refitted). The form is chosen per well by a hold-out test: both are fitted on the
first 80 % of the days in time order and the one with the lower RMS of p_wh on the last 20 % is refitted on all days.
The fitted s is reported: for a gas column it should be near 2 M g dH / (Z R T), a check on the fit.

Inverted, the relation gives p_wh from the simulated p_bh and rates; where p_bh^2 is below what the rates need
(p_wh^2 < 0) the well cannot deliver those rates against any wellhead pressure and p_wh is empty. It describes the
tubing as measured (choke and gauge position included); outside the measured range of pressures and rates it is an
extrapolation, which every row past the fit's range is flagged for.

Sources:
  [Katz 1959]  Katz, D.L. et al.: Handbook of Natural Gas Engineering, McGraw-Hill (1959), flowing gas wells
               (average temperature and compressibility method). From memory, not checked against the book.

    python run.py wellhead DATA.csv INFLOW.json [--out FILE] [--min-hours 23.5]

DATA.csv: date, well, gas_rate, oil_rate, water_rate (Sm3/d), bhp, whp (bar(a)) and optionally hours (on stream).
INFLOW.json: a run's well_inflow.json. Writes the inflow table with a wellhead_pressure column (and wellhead_flag:
'' inside the fit's range, 'extrapolated', 'cannot_lift') to --out (default well_inflow_wellhead.json beside it), and
beside that wellhead_fit.json and wellhead.png (wellhead pressure against cumulative gas per well, with the measured
days).
"""
import json
import math
import os

import numpy as np
import pandas as pd

FORMS = ("gas", "gas_liquid")


def _design(form, pwh, qg, lgr, pbh):
    cols = [pwh ** 2, qg ** 2]
    if form == "gas_liquid":
        cols.append(lgr * pbh)
    return np.column_stack(cols)


def _nonneg_lstsq(X, y):
    """least squares with every coefficient but the first kept >= 0 (a negative one dropped, the rest refitted)"""
    keep = list(range(X.shape[1]))
    while True:
        c = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
        neg = [k for k, v in zip(keep, c) if k > 0 and v < 0]
        if not neg:
            out = np.zeros(X.shape[1])
            out[keep] = c
            return out
        keep.remove(min(neg, key=lambda k: c[keep.index(k)]))


def invert(coef, pbh, qg, lgr):
    """p_wh (bar) from p_bh (bar), q_g (1e6 Sm3/d) and LGR (Sm3 per 1e6 Sm3); NaN where p_wh^2 < 0"""
    a, b = coef[0], coef[1]
    c = coef[2] if len(coef) > 2 else 0.0
    w2 = (np.asarray(pbh, float) ** 2 - b * np.asarray(qg, float) ** 2 - c * np.asarray(lgr, float) *
          np.asarray(pbh, float)) / a
    return np.where(w2 >= 0, np.sqrt(np.maximum(w2, 0.0)), np.nan)


def prepare(df, min_hours=23.5):
    """The measured days a fit uses: full flowing days with gas, WHP above 5 bar and BHP above WHP; rates per day on
    stream. Adds qg (1e6 Sm3/d) and lgr (Sm3 per 1e6 Sm3)."""
    d = df.copy()
    if "hours" in d:
        d = d[d["hours"] >= min_hours]
        on = (d["hours"] / 24.0).clip(lower=1e-9)
        for q in ("gas_rate", "oil_rate", "water_rate"):
            d[q] = d[q] / on
    d = d.dropna(subset=["gas_rate", "bhp", "whp"])
    d = d[(d["gas_rate"] > 1e4) & (d["whp"] > 5.0) & (d["bhp"] > d["whp"])]
    d = d.sort_values(["well", "date"])
    d["qg"] = d["gas_rate"] / 1e6
    d["lgr"] = (d["oil_rate"].fillna(0.0) + d["water_rate"].fillna(0.0)) / d["qg"]
    return d


def fit_well(d, test_fraction=0.2):
    """The fit of one well's prepared days (module text): {form, coefficients, s, rms_train, rms_test, rms_all,
    bias_test, n, ranges}."""
    pwh, pbh, qg, lgr = (d[k].to_numpy(float) for k in ("whp", "bhp", "qg", "lgr"))
    n = len(d)
    k = int(round(n * (1 - test_fraction)))
    tr, te = np.arange(k), np.arange(k, n)
    trials = {}
    for form in FORMS:
        X = _design(form, pwh, qg, lgr, pbh)
        c = _nonneg_lstsq(X[tr], pbh[tr] ** 2)
        pred = invert(c, pbh, qg, lgr)
        err = pred - pwh
        trials[form] = {"rms_train": float(np.sqrt(np.nanmean(err[tr] ** 2))),
                        "rms_test": float(np.sqrt(np.nanmean(err[te] ** 2))) if te.size else float("nan"),
                        "bias_test": float(np.nanmean(err[te])) if te.size else float("nan")}
    form = min(FORMS, key=lambda f: trials[f]["rms_test"] if math.isfinite(trials[f]["rms_test"]) else 1e9)
    X = _design(form, pwh, qg, lgr, pbh)
    c = _nonneg_lstsq(X, pbh ** 2)
    pred = invert(c, pbh, qg, lgr)
    return {"form": form, "coefficients": [float(v) for v in c], "s": float(np.log(c[0])) if c[0] > 0 else None,
            "n": int(n), "rms_all": float(np.sqrt(np.nanmean((pred - pwh) ** 2))), "trials": trials,
            "ranges": {"bhp": [float(pbh.min()), float(pbh.max())], "gas_rate_MSm3_d": [float(qg.min()), float(qg.max())],
                       "lgr": [float(lgr.min()), float(lgr.max())]},
            "first_date": str(d["date"].iloc[0]), "last_date": str(d["date"].iloc[-1])}


def fit(df, min_hours=23.5):
    """{well: fit_well(...)} of a DataFrame of measured days (module text, DATA.csv)."""
    d = prepare(df, min_hours)
    return {w: fit_well(g) for w, g in d.groupby("well") if len(g) >= 30}


def apply_to_inflow(doc, fits, margin=0.1):
    """The well_inflow table (table:1.0, as written) with wellhead_pressure and wellhead_flag per row (module
    text). margin: the fraction outside the fit's pressure and rate range still counted as inside."""
    doc = json.loads(json.dumps(doc))
    doc["columns"]["wellhead_pressure"] = {
        "quantity": "pressure", "unit": "bar(a)",
        "description": "Estimated wellhead flowing pressure: the well's tubing relation fitted to measured BHP, WHP "
                       "and rates (resim/wellhead.py), applied to bottomhole_pressure and the step's rates. Not "
                       "simulated; empty where the well cannot lift the rates or is shut."}
    doc["columns"]["wellhead_flag"] = {"description": "'' inside the fit's range; extrapolated; cannot_lift; no_fit"}
    for r in doc["rows"]:
        f = fits.get(r["well"])
        bhp, qg_d = r.get("bottomhole_pressure"), r.get("gas_rate") or 0.0
        r["wellhead_pressure"], r["wellhead_flag"] = None, ""
        if f is None:
            r["wellhead_flag"] = "no_fit"
            continue
        if bhp is None or not r.get("open") or qg_d <= 0:
            continue
        qg = qg_d / 1e6
        lgr = ((r.get("oil_rate") or 0.0) + (r.get("water_rate") or 0.0)) / qg
        p = float(invert(np.array(f["coefficients"]), bhp, qg, lgr))
        if not math.isfinite(p):
            r["wellhead_flag"] = "cannot_lift"
            continue
        r["wellhead_pressure"] = p
        rg = f["ranges"]
        inside = (rg["bhp"][0] * (1 - margin) <= bhp <= rg["bhp"][1] * (1 + margin) and
                  rg["gas_rate_MSm3_d"][0] * (1 - margin) <= qg <= rg["gas_rate_MSm3_d"][1] * (1 + margin))
        r["wellhead_flag"] = "" if inside else "extrapolated"
    return doc


def plot(doc, df, path, min_hours=23.5):
    """Wellhead flowing pressure against cumulative gas, one panel per well: the estimate on the run's history and
    forecast steps (doc, as apply_to_inflow writes it) and the measured full flowing days (df, DATA.csv). Cumulative
    gas is the run's sum of rate x duration and, for the measured days, the sum of every day's gas in df. History is
    every step up to the last measured day. A cross marks each
    step from which the well cannot lift its rate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = pd.DataFrame(doc["rows"])
    meas = df.sort_values(["well", "date"]).copy()
    meas["cum"] = meas.groupby("well")["gas_rate"].cumsum() / 1e9
    used = prepare(meas, min_hours)
    last_measured = str(meas["date"].max())
    wells = sorted(rows["well"].unique())
    ncol = 4
    nrow = -(-len(wells) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.9 * nrow), sharey=True, squeeze=False)
    floor = float(used["whp"].min()) if len(used) else None
    for ax, w in zip(axes.flat, wells):
        r = rows[rows["well"] == w].sort_values("date").copy()
        r["cum"] = (r["gas_rate"].fillna(0.0) * r["duration"]).cumsum() / 1e9
        u = used[used["well"] == w]
        ax.plot(u["cum"], u["whp"], ".", color="0.6", ms=2, label="measured (full flowing days)")
        h, f = r[r["date"] <= last_measured], r[r["date"] > last_measured]
        ax.plot(h["cum"], h["wellhead_pressure"], color="#2a6fdb", lw=1.6, label="estimate, history")
        ax.plot(f["cum"], f["wellhead_pressure"], color="#e07b00", lw=1.6, label="estimate, forecast")
        lift = (r["wellhead_flag"] == "cannot_lift").to_numpy()
        starts = r[lift & ~np.r_[False, lift[:-1]]]  # the first step of each run of cannot_lift steps
        for _, first in starts.iterrows():
            ax.plot(first["cum"], 0.0, "x", color="#c0262d", ms=7, mew=2, clip_on=False,
                    label="cannot lift the rate (from)")
            ax.annotate(str(first["date"])[:7], (first["cum"], 0.0), xytext=(-4, 6), textcoords="offset points",
                        ha="right", fontsize=7, color="0.25")
        if floor is not None:
            ax.axhline(floor, color="0.45", lw=0.8, ls="--")
        ax.set_title(w, fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_ylim(bottom=0.0)
    for ax in axes.flat[len(wells):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("cumulative gas (1e9 Sm3)")
    for ax in axes[:, 0]:
        ax.set_ylabel("WHFP (bar(a))")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat[1:len(wells)]:
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            if lb not in labels:
                handles.append(hd)
                labels.append(lb)
    if floor is not None:
        handles.append(plt.Line2D([], [], color="0.45", lw=0.8, ls="--"))
        labels.append(f"lowest measured WHP, any well ({floor:.0f} bar(a))")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle("Estimated wellhead flowing pressure against cumulative gas (tubing relation fitted per well, "
                 "resim/wellhead.py)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(data, inflow, out=None, min_hours=23.5, log=print):
    df = pd.read_csv(data)
    fits = fit(df, min_hours)
    out = out or os.path.join(os.path.dirname(os.path.abspath(inflow)), "well_inflow_wellhead.json")
    with open(inflow) as f:
        doc = apply_to_inflow(json.load(f), fits)
    doc["description"] = (doc.get("description", "") + " With wellhead_pressure estimated by resim/wellhead.py from "
                          f"{os.path.basename(data)}.").strip()
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    with open(os.path.join(os.path.dirname(os.path.abspath(out)), "wellhead_fit.json"), "w") as f:
        json.dump({"method": "resim/wellhead.py", "data": os.path.relpath(os.path.abspath(data), os.path.dirname(os.path.abspath(out))), "min_hours": min_hours,
                   "units": {"pressure": "bar(a)", "gas_rate": "1e6 Sm3/d", "lgr": "Sm3 per 1e6 Sm3",
                             "coefficients": "p_bh^2 = a p_wh^2 + b q_g^2 [+ c LGR p_bh]"}, "wells": fits}, f, indent=1)
    plot(doc, df, os.path.join(os.path.dirname(os.path.abspath(out)), "wellhead.png"), min_hours)
    log("well  form        n     s     RMS test / all (bar)")
    for w, ft in sorted(fits.items()):
        log(f"{w:5s} {ft['form']:10s} {ft['n']:5d} {ft['s']:.3f} {ft['trials'][ft['form']]['rms_test']:6.1f} / "
            f"{ft['rms_all']:.1f}")
    log("wrote %s" % out)
    return fits
