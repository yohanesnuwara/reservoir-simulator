"""Blind test of a history match: a case matched on the history up to a cut date, its posterior members run over the
full history (each well on its real gas rate, so the months after the cut are a prediction with the actual rates),
and scored on the months after the cut.

    python run.py blind CONFIG --full-history FILE --cut YYYY-MM-DD [--errors-from CONFIG2] [--monthly WELL]
                        [--from YYYY-MM] [--workers N] [--members N] [--summary FILE]

CONFIG is the blind case's config (history.file: the history to the cut), with its results/5_history_match/
hm_trace.npz. The score per well and quantity is the RMS of (sim - obs) / sigma over the months after the cut, with
sigma = inflation * max(rel |obs|, abs) from the history.errors of --errors-from (default CONFIG): one error model for
every case compared. Water is scored over the months the well produced gas. Writes results/blind_<cut>.npz (the
series of every member, the history, dates, wells) beside the trace, and adds the case to --summary (JSON) if given.
"""
import concurrent.futures as cf
import copy
import json
import os

import numpy as np
import pandas as pd

from .config import load_config, set_by_path
from .history import history_controls, read_history
from .model import build_model

Q = ("gas_rate", "oil_rate", "water_rate", "bhp")


def _run_member(args):
    cfg, values, paths, full = args
    cfg = copy.deepcopy(cfg)
    for p, v in zip(paths, values):
        set_by_path(cfg, p, float(v))
    try:
        model = build_model(cfg)
        hist = read_history(full, model.units, pd.Timestamp(str(cfg["start_date"])))
        res = model.simulator().run(history_controls(model, hist, cfg["history"]))
        return {w: np.array([np.asarray(res.wells[w][q], float) for q in Q]) for w in res.well_names}
    except Exception as e:                      # a failed member is left out, as in the history match
        return {"_error": repr(e)}


def blind_test(config, full_history, cut, errors_from=None, monthly=None, monthly_from=None, workers=None,
               members=0, log=print):
    """The blind test of the module text. Returns the case's scores:
    {members, failed, wells: {well: {quantity: {median, best}, water_after_cut_mean: {...}}}, monthly: {...}}."""
    d = os.path.dirname(os.path.abspath(config))
    cfg = load_config(config)
    cfg.pop("history_match", None)
    err_cfg = load_config(errors_from) if errors_from else cfg
    errors = err_cfg["history"].get("errors", {})
    infl = float(errors.get("inflation", 1.0))
    sig_of = {q: (float(errors.get(q, {}).get("rel", 0.0)), float(errors.get(q, {}).get("abs", 1.0)))
              for q in ("water_rate", "oil_rate", "bhp")}
    trace = os.path.join(d, "results", "5_history_match", "hm_trace.npz")
    z = np.load(trace)
    X, mis, paths = z["X"][-1], z["misfit"][-1], [str(p) for p in z["param_paths"]]
    mem = [m for m in range(X.shape[1]) if np.isfinite(mis[m])]
    if members:
        mem = mem[:members]
    model = build_model(cfg)
    full = os.path.abspath(full_history)
    hist = read_history(full, model.units, pd.Timestamp(str(cfg["start_date"])))
    dates = [str(t.date()) for t in hist.dates]
    wells = [w for w in hist.wells]
    with cf.ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_run_member, [(cfg, X[:, m], paths, full) for m in mem]))
    ok = [k for k, o in enumerate(out) if "_error" not in o]
    S = np.full((len(ok), len(Q), len(wells), len(dates)), np.nan)
    for r, k in enumerate(ok):
        for wi, w in enumerate(wells):
            if w in out[k]:
                S[r, :, wi] = out[k][w]
    H = np.full((len(Q), len(wells), len(dates)), np.nan)
    for wi, w in enumerate(wells):
        for qi, q in enumerate(Q):
            h = hist.data.get((w, q))
            if h is not None:
                H[qi, wi] = np.where(hist.present[w], h, np.nan)
    kept = np.array(mem)[ok]
    np.savez_compressed(os.path.join(d, "results", f"blind_{cut}.npz"), series=S, hist=H, dates=np.array(dates),
                        wells=np.array(wells), quantities=np.array(Q), members=kept, hm_misfit=mis[kept])
    after = np.array([t >= cut for t in dates])
    best = int(np.argmin(mis[kept]))
    res = {"members": int(len(ok)), "failed": int(len(mem) - len(ok)), "cut": cut, "wells": {}}
    log(f"{len(ok)} members ({len(mem) - len(ok)} failed); RMS/sigma after {cut}, median member [best-by-history "
        "member]; water Sm3/d mean after the cut, ensemble P10-P50-P90 vs actual")
    for wi, w in enumerate(wells):
        row = {}
        for q in ("water_rate", "bhp", "oil_rate"):
            qi = Q.index(q)
            h = H[qi, wi, after]
            good = np.isfinite(h) & ((h > 0) if q != "bhp" else True)
            if q == "water_rate":
                good = np.isfinite(h) & np.isfinite(H[0, wi, after]) & (H[0, wi, after] > 0)   # producing months
            if not good.any():
                continue
            rel, ab = sig_of[q]
            sig = infl * np.maximum(rel * np.abs(h[good]), ab)
            s = S[:, qi, wi][:, after][:, good]
            rms = np.sqrt(np.nanmean(((s - h[good]) / sig) ** 2, axis=1))
            row[q] = {"median": float(np.nanmedian(rms)), "best": float(rms[best])}
            if q == "water_rate":
                m = np.nanmean(s, axis=1)
                row["water_after_cut_mean"] = {"actual": float(np.mean(h[good])), "p10": float(np.nanpercentile(m, 10)),
                                               "p50": float(np.nanpercentile(m, 50)),
                                               "p90": float(np.nanpercentile(m, 90)), "best": float(m[best])}
        if row:
            res["wells"][w] = row
            wr = row.get("water_rate"), row.get("bhp"), row.get("water_after_cut_mean")
            line = f"  {w}:" + (f" water {wr[0]['median']:5.1f} [{wr[0]['best']:5.1f}]" if wr[0] else "")
            line += f"  bhp {wr[1]['median']:5.1f} [{wr[1]['best']:5.1f}]" if wr[1] else ""
            if wr[2]:
                line += (f"  water {wr[2]['p10']:6.1f} {wr[2]['p50']:6.1f} {wr[2]['p90']:6.1f} vs {wr[2]['actual']:6.1f}"
                         f" [best {wr[2]['best']:6.1f}]")
            log(line)
    if monthly and monthly in wells:
        wi, qi = wells.index(monthly), Q.index("water_rate")
        mm = [k for k in range(len(dates)) if dates[k] >= (monthly_from or cut)]
        p = np.nanpercentile(S[:, qi, wi][:, mm], [10, 50, 90], axis=0)
        res["monthly"] = {"well": monthly, "water_rate": {
            dates[k][:7]: {"actual": float(H[qi, wi, k]), "p10": float(p[0, i]), "p50": float(p[1, i]),
                           "p90": float(p[2, i]), "best": float(S[best, qi, wi, k])} for i, k in enumerate(mm)}}
        log(f"  {monthly} water, month: actual | P10 P50 P90 [best]")
        for t, v in res["monthly"]["water_rate"].items():
            log(f"    {t}: {v['actual']:5.1f} | {v['p10']:5.1f} {v['p50']:5.1f} {v['p90']:5.1f} [{v['best']:5.1f}]")
    return res


def add_to_summary(path, case, res):
    allsum = json.loads(open(path).read()) if os.path.exists(path) else {}
    allsum[case] = res
    with open(path, "w") as f:
        f.write(json.dumps(allsum, indent=1))
