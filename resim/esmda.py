"""Ensemble Smoother with Multiple Data Assimilation (ES-MDA).

Emerick, A.A. & Reynolds, A.C. (2013) "Ensemble smoother with multiple data
assimilation", Computers & Geosciences 55, 3-15.

Starting from an ensemble drawn from the prior, every member is simulated over
the history period, then all members are updated together with a Kalman-type
correction that pulls the simulated data towards (perturbed) observations.
Repeating this Na times with inflated error covariances (sum of 1/alpha = 1)
gives an ensemble of history-matched models.  The spread of that ensemble is
what the P90/P50/P10 forecast is computed from.

Parameters are bounded, so the update is done on an unbounded transform
(logit of the normalised value, on a log scale for 'loguniform').
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

from .config import with_parameters
from .history import forecast_schedule, history_controls
from .model import build_model
from .simulator import SimulationError

DEFAULT_ALPHAS = {1: [1.0], 2: [2.0, 2.0], 3: [9.333, 3.5, 2.0], 4: [9.333, 7.0, 4.0, 2.0]}


# ================================================================== priors
class Parameter:
    def __init__(self, spec):
        self.name = str(spec.get("name", spec["path"]))
        self.path = str(spec["path"])
        self.dist = str(spec.get("prior", "uniform")).lower()
        if self.dist in ("uniform", "loguniform"):
            self.lo, self.hi = float(spec["min"]), float(spec["max"])
            if not self.hi > self.lo:
                raise ValueError("Parameter %s: max must be > min" % self.name)
            if self.dist == "loguniform" and self.lo <= 0:
                raise ValueError("Parameter %s: loguniform needs min > 0" % self.name)
        elif self.dist == "normal":
            self.mean, self.sd = float(spec["mean"]), float(spec["sd"])
            self.lo = float(spec.get("min", -np.inf))
            self.hi = float(spec.get("max", np.inf))
        else:
            raise ValueError("Parameter %s: prior must be uniform, loguniform or normal" % self.name)
        self.truth = spec.get("truth")

    def sample(self, rng, n):
        if self.dist == "uniform":
            return rng.uniform(self.lo, self.hi, n)
        if self.dist == "loguniform":
            return np.exp(rng.uniform(np.log(self.lo), np.log(self.hi), n))
        return np.clip(rng.normal(self.mean, self.sd, n), self.lo, self.hi)

    def to_z(self, x):
        if self.dist == "normal":
            return (np.clip(x, self.lo, self.hi) - self.mean) / self.sd
        if self.dist == "uniform":
            u = (x - self.lo) / (self.hi - self.lo)
        else:
            u = (np.log(x) - np.log(self.lo)) / (np.log(self.hi) - np.log(self.lo))
        u = np.clip(u, 1e-6, 1 - 1e-6)
        return np.log(u / (1 - u))

    def from_z(self, z):
        if self.dist == "normal":
            return np.clip(self.mean + self.sd * z, self.lo, self.hi)
        u = 1.0 / (1.0 + np.exp(-z))
        if self.dist == "uniform":
            return self.lo + u * (self.hi - self.lo)
        return np.exp(np.log(self.lo) + u * (np.log(self.hi) - np.log(self.lo)))


# ======================================================= running members
def run_case(cfg, params, hist, horizon="full", store_maps=False):
    """Build and run one model.  horizon: 'history' | 'full' (history + forecast) | 'forecast'."""
    c = with_parameters(cfg, params)
    model = build_model(c)
    hcfg = c.get("history", {}) or {}
    steps, econ = [], None
    if hist is not None and horizon in ("history", "full"):
        steps = history_controls(model, hist, hcfg)
    if horizon in ("full", "forecast"):
        t0 = steps[-1].t_end if steps else 0.0
        fsteps, econ = forecast_schedule(model, hist, c.get("forecast", {}) or {}, t0, hcfg)
        steps = steps + fsteps
    sim = model.simulator(store_maps=store_maps)
    res = sim.run(steps, econ)
    res.n_history = hist.n if (hist is not None and horizon in ("history", "full")) else 0
    return model, res


def _worker(args):
    cfg, params, hist, horizon = args
    t0 = time.time()
    try:
        _, res = run_case(cfg, params, hist, horizon)
        res.maps = []
        res.runtime = time.time() - t0
        return res
    except (SimulationError, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        return "%s: %s" % (type(e).__name__, e)


def run_ensemble(cfg, param_sets, hist, horizon, n_workers=1, label="", log=print):
    tasks = [(cfg, p, hist, horizon) for p in param_sets]
    out = [None] * len(tasks)
    t0 = time.time()
    done = 0

    def report():
        if log and (done % max(1, len(tasks) // 4) == 0 or done == len(tasks)):
            log("    %s %d/%d runs done (%.0f s)" % (label, done, len(tasks), time.time() - t0))

    if n_workers <= 1:
        for i, t in enumerate(tasks):
            out[i] = _worker(t)
            done += 1
            report()
    else:
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context(method)) as ex:
            futs = {ex.submit(_worker, t): i for i, t in enumerate(tasks)}
            from concurrent.futures import as_completed
            for f in as_completed(futs):
                out[futs[f]] = f.result()
                done += 1
                report()
    return out


# ================================================================== ES-MDA
TRACE_KEYS = ("gas_rate", "oil_rate", "water_rate", "bhp")


def _trace_stage(results, obs, n_hist):
    """What one ensemble run gave, kept for the history-match trace: every member's simulated value of each
    observation (NaN for a failed member) and its well rates and BHP over the history periods."""
    ne = len(results)
    D = np.full((obs.n, ne), np.nan)
    wells = sorted({w for r in results if not isinstance(r, str) for w in r.wells})
    series = {q: np.full((ne, len(wells), n_hist), np.nan, dtype=np.float32) for q in TRACE_KEYS}
    for j, r in enumerate(results):
        if isinstance(r, str):
            continue
        D[:, j] = obs.extract(r.wells, r)
        for k, w in enumerate(wells):
            for q in TRACE_KEYS:
                v = np.asarray(r.wells[w][q], float)[:n_hist]
                series[q][j, k, :v.size] = v
    return {"D": D, "series": series, "series_wells": wells}


def misfit(D, obs):
    """Normalised data misfit per member: mean of ((d_sim - d_obs) / sigma)^2."""
    r = (D - obs.values[:, None]) / obs.sigma[:, None]
    return np.mean(r ** 2, axis=0)


def esmda_update(Z, D, obs, alpha, rng, svd_energy=0.999):
    """One ES-MDA analysis step on the transformed parameters Z (np x ne)."""
    ne = Z.shape[1]
    d_pert = obs.values[:, None] + np.sqrt(alpha) * obs.sigma[:, None] * rng.standard_normal(D.shape)
    dZ = (Z - Z.mean(axis=1, keepdims=True)) / np.sqrt(ne - 1)
    S = (D - D.mean(axis=1, keepdims=True)) / np.sqrt(ne - 1) / obs.sigma[:, None]
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    keep = np.searchsorted(np.cumsum(s ** 2) / max(np.sum(s ** 2), 1e-300), svd_energy) + 1
    U, s, Vt = U[:, :keep], s[:keep], Vt[:keep]
    innov = (d_pert - D) / obs.sigma[:, None]
    K = dZ @ Vt.T @ np.diag(s / (s ** 2 + alpha)) @ U.T
    return Z + K @ innov


def history_match(cfg, hist, obs, params, ne=40, alphas=None, seed=1, n_workers=1, log=print):
    rng = np.random.default_rng(seed)
    if alphas is None:
        alphas = DEFAULT_ALPHAS[4]
    alphas = [float(a) for a in alphas]
    if abs(sum(1.0 / a for a in alphas) - 1.0) > 1e-2:
        raise ValueError("ES-MDA inflation factors must satisfy sum(1/alpha) = 1, got %s" % alphas)
    npar = len(params)
    X = np.vstack([p.sample(rng, ne) for p in params])
    Z = np.vstack([p.to_z(X[i]) for i, p in enumerate(params)])
    iterations = []
    prior_results = None
    for it, alpha in enumerate(alphas):
        X = np.vstack([p.from_z(Z[i]) for i, p in enumerate(params)])
        sets = [{p.path: X[i, j] for i, p in enumerate(params)} for j in range(ne)]
        horizon = "full" if it == 0 else "history"
        log("  ES-MDA iteration %d/%d (alpha = %.3g), %s" % (it + 1, len(alphas), alpha,
                                                          "history + forecast (prior)" if it == 0 else "history"))
        results = run_ensemble(cfg, sets, hist, horizon, n_workers, label="iter %d" % (it + 1), log=log)
        ok = [j for j, r in enumerate(results) if not isinstance(r, str)]
        bad = [j for j in range(ne) if j not in ok]
        for j in bad:
            log("    member %d failed: %s" % (j, results[j]))
        if len(ok) < max(5, npar + 1):
            raise RuntimeError("Too many failed simulations (%d of %d) in iteration %d" % (len(bad), ne, it + 1))
        D = np.column_stack([obs.extract(results[j].wells, results[j]) for j in ok])
        mf = misfit(D, obs)
        iterations.append({"iteration": it, "alpha": alpha, "X": X.copy(), "ok": ok, "misfit": mf,
                           **_trace_stage(results, obs, hist.n)})
        log("    misfit (mean squared normalised residual): median %.3g, min %.3g" % (np.median(mf), mf.min()))
        if it == 0:
            prior_results = results
        Zok = esmda_update(Z[:, ok], D, obs, alpha, rng)
        Z[:, ok] = Zok
        for j in bad:     # replace failed members by a perturbed copy of a successful one
            src = ok[rng.integers(len(ok))]
            Z[:, j] = Z[:, src] + 0.05 * rng.standard_normal(npar)
    # final (posterior) ensemble: history + forecast
    X = np.vstack([p.from_z(Z[i]) for i, p in enumerate(params)])
    sets = [{p.path: X[i, j] for i, p in enumerate(params)} for j in range(ne)]
    log("  Posterior ensemble: history + forecast")
    post = run_ensemble(cfg, sets, hist, "full", n_workers, label="posterior", log=log)
    ok = [j for j, r in enumerate(post) if not isinstance(r, str)]
    for j in range(ne):
        if j not in ok:
            log("    member %d failed: %s" % (j, post[j]))
    D = np.column_stack([obs.extract(post[j].wells, post[j]) for j in ok])
    mf = misfit(D, obs)
    iterations.append({"iteration": len(alphas), "alpha": None, "X": X.copy(), "ok": ok, "misfit": mf,
                       **_trace_stage(post, obs, hist.n)})
    log("    posterior misfit: median %.3g, min %.3g" % (np.median(mf), mf.min()))
    return {
        "params": params,
        "prior_X": iterations[0]["X"], "prior_results": prior_results,
        "post_X": X, "post_results": post,
        "iterations": iterations,
        "obs": obs,
    }


def write_trace(hm, hist, d):
    """The history match iteration by iteration, for plotting convergence and the match over time later:

        hm_trace.npz                 every stage (prior, after each update): parameters, per-member misfit, the
                                     simulated value of each observation, and every member's well gas, oil and water
                                     rates and BHP over the history (internal units), with the observations
        misfit_by_member.csv         stage, member, total misfit and the misfit of each well and quantity
        parameters_by_iteration.csv  stage, member, ok, every parameter
    """
    import pandas as pd
    its, params, obs = hm["iterations"], hm["params"], hm["obs"]
    stages = ["prior"] + ["after update %d" % k for k in range(1, len(its))]
    ne = its[0]["X"].shape[1]
    mis = np.full((len(its), ne), np.nan)
    for s, it in enumerate(its):
        mis[s, it["ok"]] = it["misfit"]
    wells = its[0]["series_wells"]
    groups = sorted({(w, q) for w, q in zip(obs.well, obs.quantity)})
    gidx = {g: np.array([i for i in range(obs.n) if (obs.well[i], obs.quantity[i]) == g]) for g in groups}
    rows = []
    for s, it in enumerate(its):
        r = (it["D"] - obs.values[:, None]) / obs.sigma[:, None]
        for j in range(ne):
            row = {"stage": stages[s], "iteration": s, "member": j, "ok": j in it["ok"], "misfit": mis[s, j]}
            for g in groups:
                row["%s %s" % g] = float(np.mean(r[gidx[g], j] ** 2)) if j in it["ok"] else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(d, "misfit_by_member.csv"), index=False, float_format="%.5g")
    prow = []
    for s, it in enumerate(its):
        for j in range(ne):
            prow.append({"stage": stages[s], "iteration": s, "member": j, "ok": j in it["ok"],
                         **{p.name: it["X"][i, j] for i, p in enumerate(params)}})
    pd.DataFrame(prow).to_csv(os.path.join(d, "parameters_by_iteration.csv"), index=False, float_format="%.6g")
    np.savez_compressed(
        os.path.join(d, "hm_trace.npz"),
        stages=np.array(stages), alpha=np.array([np.nan if it["alpha"] is None else it["alpha"] for it in its]),
        param_names=np.array([p.name for p in params]), param_paths=np.array([p.path for p in params]),
        X=np.stack([it["X"] for it in its]), misfit=mis,
        D=np.stack([it["D"] for it in its]).astype(np.float32),
        obs_values=obs.values, obs_sigma=obs.sigma, obs_well=np.array(obs.well), obs_quantity=np.array(obs.quantity),
        obs_period=obs.period, dates=np.array([str(x.date()) for x in hist.dates]), t=np.asarray(hist.t, float),
        wells=np.array(wells), quantities=np.array(TRACE_KEYS),
        series=np.stack([np.stack([it["series"][q] for q in TRACE_KEYS]) for it in its]),   # stage, q, member, well, t
        hist_series=np.stack([np.stack([hist.data.get((w, q), np.full(hist.n, np.nan)) for w in wells])
                              for q in TRACE_KEYS]))                                       # q, well, t


def default_workers():
    n = os.cpu_count() or 1
    return max(1, n)
