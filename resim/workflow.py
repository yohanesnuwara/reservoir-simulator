"""End-to-end workflow:

  1. Rock & fluid data       PVT tables, relative permeability
  2. Static model            grid, structure, properties, volumetrics
  3. Dynamic model           equilibrium initialisation, wells, aquifer / drive
  4. Base case vs history    one deterministic run with the base-case inputs
  5. History match           ES-MDA ensemble conditioned to production data
  6. Forecast & uncertainty  P90 / P50 / P10 profiles and EUR
"""
import os
import time

import numpy as np
import pandas as pd

from . import plotting as P
from .config import load_config
from .diagnostics import PCTL, drive_indices, forecast_stats, volumetrics
from .export import write_well_inflow
from .esmda import write_trace, DEFAULT_ALPHAS, Parameter, default_workers, history_match, misfit, run_case, run_ensemble
from .history import build_observations, read_history


def _mk(path):
    os.makedirs(path, exist_ok=True)
    return path


def results_frame(res, model, start, which="field"):
    u = model.units
    d = pd.to_datetime(start) + pd.to_timedelta(res.t, unit="D")
    conv = {"oil_rate": "oil_rate", "water_rate": "water_rate", "gas_rate": "gas_rate", "water_inj": "water_rate",
            "gas_inj": "gas_rate", "cum_oil": "oil_volume", "cum_water": "water_volume", "cum_gas": "gas_volume",
            "cum_water_inj": "water_volume", "cum_gas_inj": "gas_volume", "pressure": "pressure", "bhp": "pressure",
            "aquifer_influx": "res_volume", "oip": "oil_volume", "gip_free": "gas_volume", "gip_sol": "gas_volume",
            "well_block_pressure": "pressure", "productivity_index": "productivity_index"}
    if which == "field":
        cols = {"date": d}
        for k, q in conv.items():
            if k in res.field:
                cols["%s [%s]" % (k, u.label(q))] = u.from_internal(res.field[k], q)
        return pd.DataFrame(cols)
    rows = []
    for w, data in res.wells.items():
        df = pd.DataFrame({"date": d, "well": w})
        for k in ("oil_rate", "water_rate", "gas_rate", "water_inj", "gas_inj", "bhp", "cum_oil", "cum_water", "cum_gas",
                  "well_block_pressure", "productivity_index"):
            df["%s [%s]" % (k, u.label(conv[k]))] = u.from_internal(np.asarray(data[k], float), conv[k])
        df["open"] = data["open"]
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def run_workflow(config, out_dir=None, n_workers=None, quick=False, log=print):
    """`config`: path to a YAML file, or an already-loaded config dict."""
    t_start = time.time()
    cfg = load_config(config) if isinstance(config, str) else config
    base = cfg["_base_dir"]
    out = _mk(out_dir or os.path.join(base, "results"))
    dirs = {k: _mk(os.path.join(out, k)) for k in ("1_data", "2_static", "3_dynamic", "4_base_case",
                                                   "5_history_match", "6_forecast")}
    fluid = str(cfg.get("reservoir_fluid", "oil")).lower()
    start = pd.Timestamp(cfg.get("start_date", "2000-01-01"))
    n_workers = n_workers or int((cfg.get("history_match", {}) or {}).get("workers", 0)) or default_workers()
    report = {"name": cfg.get("name", "Reservoir model"), "fluid": fluid}

    # ------------------------------------------------------------- 1 data
    log("[1/6] Rock and fluid properties")
    from .model import build_model
    model = build_model(cfg)
    u = model.units
    P.plot_pvt(model, os.path.join(dirs["1_data"], "pvt.png"))
    P.plot_relperm(model.relperm, os.path.join(dirs["1_data"], "relperm.png"))
    pvt = model.pvt
    pd.DataFrame({
        "pressure [%s]" % u.label("pressure"): u.from_internal(pvt.oil_p, "pressure"),
        "Rs_sat [%s]" % u.label("gor"): u.from_internal(pvt.oil_rs, "gor"),
        "Bo_sat [%s]" % u.label("bo"): 1.0 / pvt.oil_b,
        "mu_o_sat [cP]": pvt.oil_mu,
        "Bg [%s]" % u.label("bg"): u.from_internal(1.0 / np.interp(pvt.oil_p, pvt.gas_p, pvt.gas_b), "bg"),
        "mu_g [cP]": np.interp(pvt.oil_p, pvt.gas_p, pvt.gas_mu),
    }).to_csv(os.path.join(dirs["1_data"], "pvt_table.csv"), index=False, float_format="%.6g")

    # ----------------------------------------------------------- 2 static
    g = model.grid
    log("[2/6] Static model: %d x %d x %d grid (%d cells%s)" % (g.nx, g.ny, g.nz, g.n_total,
        "" if g.n == g.n_total else ", %d active" % g.n))
    P.plot_grid(model, os.path.join(dirs["2_static"], "grid_properties.png"))
    sim0 = model.simulator()
    vol = volumetrics(model, sim0._inplace(sim0.state))
    report["volumetrics"] = vol
    vt = _volumetrics_table(vol, u)
    vt.to_csv(os.path.join(dirs["2_static"], "volumetrics.csv"), index=False)
    log("      " + ", ".join("%s %s" % (q, v) for q, v in zip(vt["quantity"], vt["value"])
                            if q in ("STOIIP", "GIIP (free + solution)")))

    # ---------------------------------------------------------- 3 dynamic
    log("[3/6] Dynamic model: equilibration, wells, drive mechanisms")
    P.plot_cross_section(model, os.path.join(dirs["3_dynamic"], "initial_cross_section.png"))
    report["drive_setup"] = _drive_setup(cfg, model, sim0)

    hist = None
    hcfg = cfg.get("history", {}) or {}
    if hcfg.get("file"):
        hist = read_history(os.path.join(base, hcfg["file"]), u, start)
        missing = [w for w in hist.wells if w not in {m.name for m in model.wells}]
        if missing:
            log("      warning: wells in the production file but not in the config: %s" % ", ".join(missing))
        log("      production history: %d periods, %s to %s, wells %s" % (
            hist.n, hist.dates[0].date(), hist.dates[-1].date(), ", ".join(hist.wells)))

    # -------------------------------------------------------- 4 base case
    log("[4/6] Base case simulation" + (" vs history" if hist else ""))
    t0 = time.time()
    model, base_res = run_case(cfg, {}, hist, "full", store_maps=True)
    log("      done in %.1f s (%d time steps, %d Newton iterations)" % (
        time.time() - t0, base_res.stats["time_steps"], base_res.stats["newton_iterations"]))
    results_frame(base_res, model, start, "field").to_csv(os.path.join(dirs["4_base_case"], "field_results.csv"),
                                                           index=False, float_format="%.6g")
    results_frame(base_res, model, start, "wells").to_csv(os.path.join(dirs["4_base_case"], "well_results.csv"),
                                                           index=False, float_format="%.6g")
    # the producers' inflow for engineering_toolbox (production profile, pipe network): see export.py
    write_well_inflow(base_res, model, start, report["name"], os.path.join(dirs["4_base_case"], "well_inflow.json"))
    nh = hist.n if hist else 0
    maps, titles = [base_res.maps[0]], ["Initial"]
    if nh:
        maps.append(base_res.maps[nh]); titles.append("End of history (%s)" % hist.dates[-1].date())
    maps.append(base_res.maps[-1]); titles.append("End of forecast")
    P.plot_cross_section(model, os.path.join(dirs["4_base_case"], "saturation_cross_sections.png"), maps, titles)
    drive = drive_indices(model, base_res, fluid)
    P.plot_drive(drive, start, os.path.join(dirs["4_base_case"], "drive_indices.png"),
                 t_hist_end=hist.t[-1] if hist else None)
    P.plot_pressure([base_res], model, start, os.path.join(dirs["4_base_case"], "pressure.png"), hist,
                    "Base case average reservoir pressure (HCPV-weighted)")
    report["drive"] = {k: (float(v[nh - 1]) if nh else float(v[-1])) for k, v in drive["indices"].items()}
    report["mb_error"] = {k: float(np.max(np.abs(base_res.field["mb_error_" + k]))) for k in ("oil", "gas")}
    obs = None
    if hist:
        obs = build_observations(model, hist, hcfg)
        report["base_misfit"] = float(misfit(obs.extract(base_res.wells, base_res)[:, None], obs)[0])
        qs = [q for q in hcfg.get("match", ["oil_rate", "water_rate", "gas_rate"])]
        P.plot_field_match(hist, model, os.path.join(dirs["4_base_case"], "field_vs_history.png"), base_res,
                           title="Base case vs observed (before history matching)")
        P.plot_match(hist, qs, model, os.path.join(dirs["4_base_case"], "wells_vs_history.png"), base_res,
                     title="Base case vs observed, per well")
        log("      base-case misfit %.3g  (1 = within measurement error)" % report["base_misfit"])

    # ---------------------------------------------------- 5 history match
    hmc = cfg.get("history_match", {}) or {}
    params = [Parameter(p) for p in (hmc.get("parameters") or [])]
    fs_prior = fs_post = None
    hm = None
    if params:
        ne = int(hmc.get("ensemble_size", 40))
        alphas = hmc.get("alphas") or DEFAULT_ALPHAS[int(hmc.get("iterations", 4))]
        if quick:
            ne = min(ne, 16)
            alphas = DEFAULT_ALPHAS[2]
        if hist is not None:
            log("[5/6] History matching with ES-MDA: %d parameters, %d members, %d iterations, %d workers"
                % (len(params), ne, len(alphas), n_workers))
            hm = history_match(cfg, hist, obs, params, ne=ne, alphas=alphas, seed=int(hmc.get("seed", 1)),
                               n_workers=n_workers, log=log)
            _hm_outputs(hm, hist, model, hcfg, dirs["5_history_match"], u)
            report["hm"] = hm
            post_ok = [r for r in hm["post_results"] if not isinstance(r, str)]
            prior_ok = [r for r in hm["prior_results"] if not isinstance(r, str)]
            fs_post = forecast_stats(post_ok, nh, fluid)
            fs_prior = forecast_stats(prior_ok, nh, fluid)
        else:
            log("[5/6] No production history: skipping history matching (prior Monte Carlo instead)")
            rng = np.random.default_rng(int(hmc.get("seed", 1)))
            X = np.vstack([p.sample(rng, ne) for p in params])
            sets = [{p.path: X[i, j] for i, p in enumerate(params)} for j in range(ne)]
            runs = run_ensemble(cfg, sets, None, "forecast", n_workers, label="prior", log=log)
            fs_post = forecast_stats([r for r in runs if not isinstance(r, str)], 0, fluid)
    else:
        log("[5/6] No uncertain parameters defined (history_match.parameters): skipping")

    # ------------------------------------------------------ 6 forecast
    log("[6/6] Forecast and uncertainty")
    truth = None
    if params and all(p.truth is not None for p in params):
        log("      synthetic case: running the 'truth' model for comparison")
        _, truth = run_case(cfg, {p.path: float(p.truth) for p in params}, hist,
                            "full" if hist is not None else "forecast")
        prim = "cum_oil" if fluid == "oil" else "cum_gas"
        report["truth_eur"] = float(truth.field[prim][-1])
    if fs_post is None:
        fs_post = forecast_stats([base_res], nh, fluid)
    report["forecast"] = fs_post
    report["forecast_prior"] = fs_prior
    P.plot_fan(fs_post, fs_prior, hist, model, fluid, os.path.join(dirs["6_forecast"], "forecast_fan.png"), start,
               truth)
    if fs_post["n_members"] > 1:
        P.plot_eur(fs_post, fs_prior, model, fluid, os.path.join(dirs["6_forecast"], "eur_distribution.png"),
                   report.get("truth_eur"))
    if hm is not None:
        P.plot_pressure(hm["post_results"], model, start, os.path.join(dirs["6_forecast"], "pressure_fan.png"), hist,
                        "Average reservoir pressure, history-matched ensemble")
    _forecast_outputs(fs_post, fs_prior, model, start, fluid, dirs["6_forecast"], hm)
    report["runtime_s"] = time.time() - t_start
    path = _write_report(report, cfg, model, hist, out, fluid, start)
    log("Done in %.0f s. Report: %s" % (report["runtime_s"], path))
    return report


# ====================================================================== helpers
def _volumetrics_table(vol, u):
    def big(v, q):
        x, lab = u.big(v, q)
        return "%.4g %s" % (x if abs(x) > 1e-9 else 0.0, lab)
    return pd.DataFrame({
        "quantity": ["Bulk volume", "Pore volume", "Hydrocarbon pore volume", "STOIIP", "GIIP (free + solution)",
                     "  of which free gas (gas cap / gas zone)", "Initial pressure (HCPV avg)", "Bubble point (oil zone)",
                     "Initial solution GOR", "Average porosity", "Average permeability (PV-weighted)",
                     "Average initial water saturation (HC zone)"],
        "value": [
            "%.4g %s" % (u.from_internal(vol["bulk_volume_rm3"], "res_volume") * 1e-6, "million " + u.label("res_volume")),
            "%.4g %s" % (u.from_internal(vol["pore_volume_rm3"], "res_volume") * 1e-6, "million " + u.label("res_volume")),
            "%.4g %s" % (u.from_internal(vol["hc_pore_volume_rm3"], "res_volume") * 1e-6, "million " + u.label("res_volume")),
            big(vol["stoiip_sm3"], "oil_volume"),
            big(vol["giip_free_sm3"] + vol["giip_solution_sm3"], "gas_volume"),
            big(vol["giip_free_sm3"], "gas_volume"),
            "%.1f %s" % (u.from_internal(vol["initial_pressure_bar"], "pressure"), u.label("pressure")),
            "%.1f %s" % (u.from_internal(vol["bubble_point_bar"], "pressure"), u.label("pressure")),
            "%.1f %s" % (u.from_internal(vol["rsi_sm3_sm3"], "gor"), u.label("gor")),
            "%.3f" % vol["avg_porosity"], "%.1f mD" % vol["avg_perm_md"], "%.3f" % vol["avg_swi_hc_zone"],
        ]}).pipe(_drop_oil_rows, vol)


def _drop_oil_rows(df, vol):
    if vol["stoiip_sm3"] > 1e-6 * max(vol["giip_free_sm3"], 1.0):
        return df
    return df[~df["quantity"].isin(["STOIIP", "Bubble point (oil zone)", "Initial solution GOR"])].reset_index(drop=True)


def _drive_setup(cfg, model, sim):
    lines = []
    init = model.init
    if init.goc > -1e8 and init.goc < init.owc:
        lines.append("Gas cap present (GOC at %.1f %s)" % (model.units.from_internal(init.goc, "length"),
                                                           model.units.label("length")))
    if sim.aquifer is not None:
        aq = sim.aquifer
        lines.append("Fetkovich aquifer connected to the grid boundary '%s': aquifer pore volume = %.3g x reservoir pore volume, "
                     "productivity index = %.4g %s" % (
                         aq.location, aq.vpa / float(np.sum(model.grid.pv0)),
                         model.units.from_internal(aq.J_total, "productivity_index"),
                         model.units.label("productivity_index")))
    if any(not w.is_producer for w in model.wells):
        lines.append("Injection wells: %s" % ", ".join("%s (%s)" % (w.name, w.fluid) for w in model.wells if not w.is_producer))
    if model.cr > 0:
        lines.append("Rock compressibility %.3g %s" % (model.units.from_internal(model.cr, "compressibility"),
                                                       model.units.label("compressibility")))
    ip = sim._inplace(sim.state)
    pb, pi = init.pb_oil, ip["pressure"]
    if init.rs_oil > 0 and pb > 0 and ip["oip"] > 1e-6 * max(ip["gip_free"], 1.0):
        state = "undersaturated" if pi > pb * 1.01 else "saturated"
        lines.append("Oil is %s at initial conditions (pi = %.0f, pb = %.0f %s); solution-gas drive starts once p < pb"
                     % (state, model.units.from_internal(pi, "pressure"), model.units.from_internal(pb, "pressure"),
                        model.units.label("pressure")))
    return lines


def _hm_outputs(hm, hist, model, hcfg, d, u):
    params = hm["params"]
    prior, post = hm["prior_X"], hm["post_X"]
    rows = []
    for i, p in enumerate(params):
        rows.append({"parameter": p.name, "config path": p.path, "prior": p.dist,
                     "prior min": p.lo, "prior max": p.hi,
                     "posterior P90 (low)": np.percentile(post[i], 10), "posterior P50": np.percentile(post[i], 50),
                     "posterior P10 (high)": np.percentile(post[i], 90), "posterior mean": post[i].mean(),
                     "truth": p.truth})
    pd.DataFrame(rows).to_csv(os.path.join(d, "parameter_summary.csv"), index=False, float_format="%.5g")
    pd.DataFrame(post.T, columns=[p.name for p in params]).to_csv(os.path.join(d, "posterior_ensemble.csv"),
                                                                  index_label="member", float_format="%.6g")
    pd.DataFrame(prior.T, columns=[p.name for p in params]).to_csv(os.path.join(d, "prior_ensemble.csv"),
                                                                   index_label="member", float_format="%.6g")
    pd.DataFrame({"stage": ["prior"] + ["after iteration %d" % k for k in range(1, len(hm["iterations"]))],
                  "median misfit": [np.median(it["misfit"]) for it in hm["iterations"]],
                  "min misfit": [np.min(it["misfit"]) for it in hm["iterations"]],
                  "successful runs": [len(it["ok"]) for it in hm["iterations"]]}).to_csv(
        os.path.join(d, "misfit_by_iteration.csv"), index=False, float_format="%.4g")
    write_trace(hm, hist, d)
    qs = list(hcfg.get("match", ["oil_rate", "water_rate", "gas_rate"]))
    P.plot_parameters(hm, os.path.join(d, "parameters.png"))
    P.plot_misfit(hm, os.path.join(d, "misfit.png"))
    P.plot_field_match(hist, model, os.path.join(d, "field_match.png"), hm["post_results"], hm["prior_results"],
                       title="History match, field totals: prior (grey) vs history-matched ensemble (blue)")
    P.plot_match(hist, qs, model, os.path.join(d, "well_match.png"), hm["post_results"], hm["prior_results"],
                 title="History match per well: prior (grey) vs history-matched ensemble (blue)")


def _forecast_outputs(fs, fs_prior, model, start, fluid, d, hm):
    u = model.units
    t = fs["t"]
    rate_u, vol_u = ("oil_rate", "oil_volume") if fluid == "oil" else ("gas_rate", "gas_volume")
    rk, ck = ("oil_rate", "cum_oil") if fluid == "oil" else ("gas_rate", "cum_gas")
    cols = {"date": pd.to_datetime(start) + pd.to_timedelta(t, unit="D")}
    for k in PCTL:
        cols["%s %s rate [%s]" % (k, fluid, u.label(rate_u))] = u.from_internal(fs["stats"][rk][k], rate_u)
    for k in PCTL:
        cols["%s cumulative %s [%s]" % (k, fluid, u.label(vol_u))] = u.from_internal(fs["stats"][ck][k], vol_u)
    for k in PCTL:
        cols["%s water rate [%s]" % (k, u.label("water_rate"))] = u.from_internal(fs["stats"]["water_rate"][k], "water_rate")
    for k in PCTL:
        cols["%s pressure [%s]" % (k, u.label("pressure"))] = u.from_internal(fs["stats"]["pressure"][k], "pressure")
    pd.DataFrame(cols).to_csv(os.path.join(d, "forecast_percentiles.csv"), index=False, float_format="%.6g")
    rows = []
    for name in ("EUR", "Remaining"):
        main = "history-matched" if hm is not None else ("prior Monte Carlo" if fs["n_members"] > 1 else "base case")
        for lab, fsx in ((main, fs), ("prior", fs_prior)):
            if fsx is None:
                continue
            s = fsx["summary"][name]
            rows.append({"quantity": "%s %s" % (name, fluid), "ensemble": lab, "unit": u.big(1, vol_u)[1],
                         "P90 (low)": u.big(s["P90"], vol_u)[0], "P50": u.big(s["P50"], vol_u)[0],
                         "P10 (high)": u.big(s["P10"], vol_u)[0], "mean": u.big(s["mean"], vol_u)[0]})
    pd.DataFrame(rows).to_csv(os.path.join(d, "eur_summary.csv"), index=False, float_format="%.5g")
    me = pd.DataFrame({"member": np.arange(fs["eur"].size),
                       "EUR [%s]" % u.big(1, vol_u)[1]: u.big(fs["eur"], vol_u)[0],
                       "remaining [%s]" % u.big(1, vol_u)[1]: u.big(fs["remaining"], vol_u)[0]})
    if hm is not None:
        ok = [j for j, r in enumerate(hm["post_results"]) if not isinstance(r, str)]
        me["member"] = ok
        for i, p in enumerate(hm["params"]):
            me[p.name] = hm["post_X"][i][ok]
    me.to_csv(os.path.join(d, "members_eur.csv"), index=False, float_format="%.6g")


def _md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(("%.4g" % v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def _write_report(rep, cfg, model, hist, out, fluid, start):
    u = model.units
    L = ["# %s - simulation report" % rep["name"], ""]
    L.append("Units: **%s**. Generated by `resim` (from-scratch black-oil simulator). Runtime %.0f s." % (u.system, rep["runtime_s"]))
    L += ["", "## 1-2. Data and static model", "", _md_table(_volumetrics_table(rep["volumetrics"], u)), "",
          "![PVT](1_data/pvt.png)", "", "![Rel perm](1_data/relperm.png)", "", "![Grid](2_static/grid_properties.png)", ""]
    L += ["## 3. Dynamic model and drive mechanisms", ""] + ["- " + s for s in rep["drive_setup"]] + [""]
    L += ["![Initial section](3_dynamic/initial_cross_section.png)", ""]
    L += ["## 4. Base case", ""]
    if "base_misfit" in rep:
        L.append("Base-case misfit: **%.3g** (normalised; about 1 means the model reproduces the data within the "
                 "assumed measurement error)." % rep["base_misfit"])
    L.append("")
    L.append("Drive indices at %s (material balance on the base case):" % ("end of history" if hist else "end of run"))
    L.append("")
    for k, v in sorted(rep["drive"].items(), key=lambda kv: -kv[1]):
        L.append("- %s: %.0f%%" % (k, 100 * v))
    mb = ("oil %.1e of STOIIP, gas %.1e of GIIP" % (rep["mb_error"]["oil"], rep["mb_error"]["gas"])
          if fluid == "oil" else "gas %.1e of GIIP" % rep["mb_error"]["gas"])
    L += ["", "Simulator material-balance error (max over the run): %s." % mb, ""]
    if hist:
        L += ["![Base field](4_base_case/field_vs_history.png)", ""]
    L += ["![Drive](4_base_case/drive_indices.png)", "", "![Sections](4_base_case/saturation_cross_sections.png)", ""]
    if rep.get("hm"):
        hm = rep["hm"]
        its = hm["iterations"]
        L += ["## 5. History match (ES-MDA)", "",
              "Ensemble of %d members, %d assimilation steps. Median misfit: prior **%.3g** -> history-matched **%.3g**."
              % (len(hm["post_X"][0]), len(its) - 1, np.median(its[0]["misfit"]), np.median(its[-1]["misfit"])), ""]
        rows = []
        for i, p in enumerate(hm["params"]):
            post = hm["post_X"][i]
            rows.append({"parameter": p.name, "prior range": "%.3g - %.3g" % (p.lo, p.hi),
                         "posterior P90/P50/P10": "%.3g / %.3g / %.3g" % (np.percentile(post, 10), np.percentile(post, 50),
                                                                         np.percentile(post, 90)),
                         "truth": "-" if p.truth is None else "%.3g" % float(p.truth)})
        L += [_md_table(pd.DataFrame(rows)), "",
              "![Field match](5_history_match/field_match.png)", "", "![Well match](5_history_match/well_match.png)", "",
              "![Parameters](5_history_match/parameters.png)", "", "![Misfit](5_history_match/misfit.png)", ""]
    fs = rep["forecast"]
    vol_u = "oil_volume" if fluid == "oil" else "gas_volume"
    L += ["## 6. Forecast and uncertainty", "",
          "P90 = low case (90% probability that the outcome is at least this), P10 = high case (SPE-PRMS convention).", ""]
    rows = []
    for name in ("EUR", "Remaining"):
        s = fs["summary"][name]
        rows.append({"quantity": "%s %s (%s)" % (name, fluid, u.big(1, vol_u)[1]),
                     "P90 (low)": u.big(s["P90"], vol_u)[0], "P50": u.big(s["P50"], vol_u)[0],
                     "P10 (high)": u.big(s["P10"], vol_u)[0]})
        if rep.get("forecast_prior") is not None:
            s = rep["forecast_prior"]["summary"][name]
            rows.append({"quantity": "  same, prior (no history match)",
                         "P90 (low)": u.big(s["P90"], vol_u)[0], "P50": u.big(s["P50"], vol_u)[0],
                         "P10 (high)": u.big(s["P10"], vol_u)[0]})
    L += [_md_table(pd.DataFrame(rows)), ""]
    if rep.get("truth_eur") is not None:
        tv = u.big(rep["truth_eur"], vol_u)[0]
        s = fs["summary"]["EUR"]
        inside = u.big(s["P90"], vol_u)[0] <= tv <= u.big(s["P10"], vol_u)[0]
        L += ["Synthetic check: the true EUR is **%.4g %s**, which is %s the P90-P10 range." % (
            tv, u.big(1, vol_u)[1], "inside" if inside else "OUTSIDE"), ""]
    L += ["EUR includes production to date; 'Remaining' is forecast production only. The P-value profiles are "
          "computed per time step, so the P50 rate curve is not a single model; `members_eur.csv` lists every "
          "member's EUR and parameters so you can pick representative P90/P50/P10 models.", "",
          "![Fan](6_forecast/forecast_fan.png)", ""]
    if fs["n_members"] > 1:
        L += ["![EUR](6_forecast/eur_distribution.png)", ""]
    if rep.get("hm"):
        L += ["![Pressure](6_forecast/pressure_fan.png)", ""]
    path = os.path.join(out, "report.md")
    with open(path, "w") as f:
        f.write("\n".join(L))
    return path
