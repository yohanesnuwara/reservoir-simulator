"""Volumetrics, material-balance drive indices, probabilistic forecast statistics and the diagnosis of a
history-match round."""
import os

import numpy as np

# Petroleum convention (SPE-PRMS): P90 is the LOW estimate (90% probability that
# the actual value is at least this large), P10 the HIGH estimate.
PCTL = {"P90": 10.0, "P50": 50.0, "P10": 90.0}


def volumetrics(model, sim_initial, aquifer=None):
    u = model.units
    ip = sim_initial
    g = model.grid
    hc = 1.0 - model.init.sw
    out = {
        "bulk_volume_rm3": float(np.sum(g.bulk_volume)),
        "pore_volume_rm3": ip["pv"],
        "hc_pore_volume_rm3": ip["hcpv"],
        "stoiip_sm3": ip["oip"],
        "giip_free_sm3": ip["gip_free"],
        "giip_solution_sm3": ip["gip_sol"],
        "wiip_sm3": ip["wip"],
        "initial_pressure_bar": ip["pressure"],
        "bubble_point_bar": model.init.pb_oil,
        "rsi_sm3_sm3": model.init.rs_oil,
        "avg_porosity": float(np.average(g.poro, weights=g.bulk_volume * g.ntg)),
        "avg_perm_md": float(np.average(g.kx, weights=g.pv0)),
        "avg_swi_hc_zone": float(np.average(model.init.sw[hc > 0.01], weights=g.pv0[hc > 0.01])) if np.any(hc > 0.01) else 1.0,
    }
    return out


def _pvt_at(pvt, p, rsi):
    p = np.atleast_1d(np.asarray(p, float))
    rs_s = pvt.rs_sat(p)
    rs = np.minimum(rsi, rs_s)
    sat = rs >= rs_s - 1e-12
    bo, _ = pvt.oil(p, rs, sat)
    bg, _ = pvt.gas(p)
    bw, _ = pvt.water(p)
    return 1.0 / bo, rs, 1.0 / bg, 1.0 / bw


def drive_indices(model, res, fluid="oil"):
    """Havlena-Odeh material balance split of the reservoir energy into drive
    mechanisms (fractions that sum to 1), plus the material-balance closure.

    Oil: depletion (oil + solution gas expansion), gas cap expansion,
         rock & connate-water compaction, aquifer influx, injection.
    Gas: gas expansion, compaction, aquifer influx, injection.
    """
    pvt = model.pvt
    f = res.field
    ip = res.initial
    p = f["pressure"]
    pi = ip["pressure"]
    g = model.grid
    hcmask = (1.0 - model.init.sw) > 0.01
    swi = float(np.average(model.init.sw[hcmask], weights=g.pv0[hcmask])) if hcmask.any() else 0.2
    cw, cf = pvt.cw, model.cr
    We = f["aquifer_influx"]
    winj = f["cum_water_inj"]
    ginj = f["cum_gas_inj"]
    Np, Gp, Wp = f["cum_oil"], f["cum_gas"], f["cum_water"]
    Bo, Rs, Bg, Bw = _pvt_at(pvt, p, model.init.rs_oil)
    Boi, Rsi, Bgi, Bwi = (float(a[0]) for a in _pvt_at(pvt, [pi], model.init.rs_oil))
    dp = pi - p
    if fluid == "oil" and ip["oip"] > 0:
        N = ip["oip"]
        m = ip["gip_free"] * Bgi / (N * Boi)
        F = Np * Bo + (Gp - Np * Rs) * Bg + Wp * Bw
        terms = {
            "Depletion (oil + solution gas)": N * ((Bo - Boi) + (Rsi - Rs) * Bg),
            "Gas cap expansion": N * m * Boi * (Bg / Bgi - 1.0),
            "Compaction + connate water": N * (1 + m) * Boi * (cw * swi + cf) / (1 - swi) * dp,
            "Aquifer influx": We,
            "Water injection": winj * Bw,
            "Gas injection": ginj * Bg,
        }
    else:
        G = ip["gip_free"] + ip["gip_sol"]
        F = Gp * Bg + Wp * Bw
        terms = {
            "Gas expansion": G * (Bg - Bgi),
            "Compaction + connate water": G * Bgi * (cw * swi + cf) / (1 - swi) * dp,
            "Aquifer influx": We,
            "Water injection": winj * Bw,
            "Gas injection": ginj * Bg,
        }
    terms = {k: np.maximum(v, 0.0) for k, v in terms.items() if np.max(np.abs(v)) > 1e-9 * max(np.max(F), 1.0)}
    total = sum(terms.values())
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = {k: np.where(total > 0, v / total, np.nan) for k, v in terms.items()}
        closure = np.where(F > 0, (total - F) / F, np.nan)
    return {"t": res.t, "indices": idx, "closure": closure}


def percentiles(M):
    """Per-column P90 / P50 / P10 (petroleum convention) of a members x times matrix."""
    return {k: np.percentile(M, q, axis=0) for k, q in PCTL.items()}


def forecast_stats(results, n_history, fluid="oil"):
    """Ensemble forecast statistics.  `results`: list of Results (failed members skipped)."""
    ok = [r for r in results if not isinstance(r, str)]
    t = ok[0].t
    keys = ["oil_rate", "water_rate", "gas_rate", "cum_oil", "cum_gas", "cum_water", "pressure"]
    M = {k: np.vstack([r.field[k] for r in ok]) for k in keys}
    prim = "cum_oil" if fluid == "oil" else "cum_gas"
    eur = M[prim][:, -1]
    hist_end = M[prim][:, n_history - 1] if n_history > 0 else np.zeros(len(ok))
    remaining = eur - hist_end
    stats = {k: percentiles(v) for k, v in M.items()}
    summ = {}
    for name, arr in (("EUR", eur), ("Remaining", remaining)):
        summ[name] = {k: float(np.percentile(arr, q)) for k, q in PCTL.items()}
        summ[name]["mean"] = float(np.mean(arr))
    # members whose EUR is closest to each percentile ("representative models")
    reps = {k: int(np.argmin(np.abs(eur - summ["EUR"][k]))) for k in PCTL}
    return {"t": t, "M": M, "stats": stats, "eur": eur, "remaining": remaining, "summary": summ,
            "representative": reps, "n_members": len(ok)}


def diagnose_history_match(trace_path, config_path, md=True):
    """A history-match round read from its trace (results/5_history_match/hm_trace.npz) and its config: the step
    that decides how to change the parametrisation for the next round. Returns text (markdown tables if md):
      * the misfit by stage (median / best);
      * per well and quantity, worst first: the prior and posterior misfit and the mean normalised residual
        (sim - obs) / sigma over the first and the last third of its observations. The same sign in both is a bias
        (level), a change of sign or size a trend (depletion, breakthrough);
      * every parameter's posterior P10-P50-P90 against its prior range, flagged when its P50 sits within 3 % of a
        bound (the data push it further than the prior allows: a missing or wrong parameter) or when the ensemble
        collapsed (P10-P90 within 2 % of the range)."""
    import yaml
    z = np.load(trace_path)
    stages, X, mis, D = list(z["stages"]), z["X"], z["misfit"], z["D"]
    obs, sig = z["obs_values"], z["obs_sigma"]
    ow, oq, op = z["obs_well"], z["obs_quantity"], z["obs_period"]
    names = list(z["param_names"])
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    # YAML 1.1 reads 2.0e7 as text: cast
    prior = {p["name"]: (float(p["min"]), float(p["max"]), p["prior"]) for p in cfg["history_match"]["parameters"]}
    case = os.path.basename(os.path.dirname(os.path.abspath(config_path)))

    out = []
    p = out.append
    p(f"## {case}: misfit by stage (median / best)")
    for s, st in enumerate(stages):
        p(f"- {st}: {np.nanmedian(mis[s]):.2f} / {np.nanmin(mis[s]):.2f}")

    groups = sorted({(w, q) for w, q in zip(ow, oq)})
    rows = []
    for g in groups:
        idx = np.where((ow == g[0]) & (oq == g[1]))[0]
        idx = idx[np.argsort(op[idx])]
        r0 = (D[0][idx] - obs[idx, None]) / sig[idx, None]
        r1 = (D[-1][idx] - obs[idx, None]) / sig[idx, None]
        third = max(1, idx.size // 3)
        early = np.nanmedian(np.nanmean(r1[:third], axis=0))
        late = np.nanmedian(np.nanmean(r1[-third:], axis=0))
        rows.append((g, np.nanmedian(np.nanmean(r0 ** 2, axis=0)), np.nanmedian(np.nanmean(r1 ** 2, axis=0)),
                     early, late, idx.size))
    rows.sort(key=lambda r: -r[2])
    p("")
    p("## misfit by well and quantity, worst first (posterior; residual = (sim - obs) / sigma)")
    p("| well | quantity | n | prior | posterior | early residual | late residual | reading |")
    p("|---|---|---|---|---|---|---|---|")
    for (w, q), a, b, e, l, n in rows:
        if abs(e) > 1 and abs(l) > 1 and np.sign(e) == np.sign(l):
            reading = "bias: sim %s throughout" % ("high" if e > 0 else "low")
        elif abs(l - e) > 2:
            reading = "trend: sim %s over time" % ("rises against obs" if l > e else "falls against obs")
        else:
            reading = "ok" if b < 2 else "scatter"
        p(f"| {w} | {q} | {n} | {a:.1f} | {b:.1f} | {e:+.1f} | {l:+.1f} | {reading} |")

    p("")
    p("## parameters (posterior P10-P90 against the prior)")
    p("| parameter | prior | posterior P10 | P50 | P90 | flag |")
    p("|---|---|---|---|---|---|")
    for i, nme in enumerate(names):
        lo, hi, kind = prior.get(nme, (np.nan, np.nan, ""))
        v = X[-1, i]
        q10, q50, q90 = np.percentile(v, [10, 50, 90])
        if kind == "loguniform":
            pos = lambda x: (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo))  # noqa: E731
        else:
            pos = lambda x: (x - lo) / (hi - lo)  # noqa: E731
        flag = []
        if pos(q50) < 0.03:
            flag.append("ON LOWER BOUND")
        if pos(q50) > 0.97:
            flag.append("ON UPPER BOUND")
        if abs(pos(q90) - pos(q10)) < 0.02:
            flag.append("collapsed")
        p(f"| {nme} | {lo:g}-{hi:g} {kind} | {q10:.4g} | {q50:.4g} | {q90:.4g} | {', '.join(flag)} |")
    text = "\n".join(out)
    return text if md else text.replace("|", " ").replace("---", "")
