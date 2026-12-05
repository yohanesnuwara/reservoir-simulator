"""Fully-implicit three-phase black-oil reservoir simulator.

Formulation
-----------
Primary unknowns per cell:  p (oil pressure), Sw, and X where
    X = Sg  in "saturated" cells   (free gas present, Rs = Rs_sat(p), Rv = Rv_sat(p))
    X = Rs  in "undersaturated" cells (no free gas, oil above its bubble point)
    X = Rv  in "undersaturated gas" cells (no oil, gas above its dew point, Sg = 1 - Sw); only with
            vaporised oil (a gas table with Rv: gas condensate, volatile oil)
The hydrocarbon state switches automatically when free gas or oil appears or vanishes.

Conservation of water, oil and gas surface volumes in every cell:

    d/dt [ PV * Sw * bw ]                          + div(Fw) + Qw = 0
    d/dt [ PV * (So * bo + Rv * Sg * bg) ]         + div(Fo) + Qo = 0
    d/dt [ PV * (Sg * bg + Rs * So * bo) ]         + div(Fg) + Qg = 0

the oil (condensate) carried by the gas phase flowing with it (Fo includes Rv * bg * gas flux).  Without
vaporised oil Rv = 0 and this is the classical black-oil model.

with b = 1/B, two-point flux approximation, single-point upstream weighting,
gravity and capillary pressure.  Each Newton iteration builds the exact Jacobian
with forward-mode AD (see ad.py) and solves it with a sparse direct solver.
Wells use a Peaceman well index and an extra BHP unknown per well, with
automatic switching between rate and BHP control.
"""
from dataclasses import dataclass, field as dc_field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import ad
from .ad import AD, jac_block
from .units import GRAVITY

RATE_COEF = {
    "orat": (1.0, 0.0, 0.0),
    "wrat": (0.0, 1.0, 0.0),
    "grat": (0.0, 0.0, 1.0),
    "lrat": (1.0, 1.0, 0.0),
}


# Per-well inflow at the end of each report step (see Simulator.well_inflow), reported beside the step averages.
INFLOW_KEYS = ("well_block_pressure", "productivity_index", "reservoir_rate",
               "flowing_oil_rate", "flowing_water_rate", "flowing_gas_rate")

# Relative BHP offset that restarts a rate-controlled well whose BHP has crossed every perforation pressure.
_FLOW_MARGIN = 1e-9


class SimulationError(RuntimeError):
    pass


@dataclass
class SimOptions:
    dt_init: float = 1.0          # days
    dt_max: float = 60.0
    dt_min: float = 1e-4
    max_newton: int = 15
    max_cuts: int = 12
    cnv_tol: float = 1e-3
    mb_tol: float = 1e-6
    ds_max: float = 0.2           # max saturation change per Newton iteration
    dp_max_rel: float = 0.2       # max relative pressure change per Newton iteration
    ds_target: float = 0.1        # time-step control targets
    dp_target: float = 30.0       # bar
    max_steps: int = 0            # stop a run that needs more time steps than this (0: no limit); an ensemble
                                  # then replaces the member instead of waiting on it
    store_maps: bool = False
    probe_cells: tuple = ()       # active cell numbers whose pressure is recorded at every report step
    verbose: bool = False


@dataclass
class State:
    p: np.ndarray
    sw: np.ndarray
    x: np.ndarray
    sat: np.ndarray
    bhp: np.ndarray
    t: float = 0.0
    ug: np.ndarray = None         # undersaturated gas (X = Rv); never together with sat

    def __post_init__(self):
        if self.ug is None:
            self.ug = np.zeros(self.p.shape, bool)

    def copy(self):
        return State(self.p.copy(), self.sw.copy(), self.x.copy(), self.sat.copy(), self.bhp.copy(), self.t,
                     self.ug.copy())

    def sg(self):
        return np.where(self.sat, self.x, np.where(self.ug, 1.0 - self.sw, 0.0))


@dataclass
class ReportStep:
    t_end: float                  # days since start
    controls: dict                # well name -> Control
    forecast: bool = False


@dataclass
class Results:
    well_names: list
    t: list = dc_field(default_factory=list)
    wells: dict = dc_field(default_factory=dict)       # name -> dict of lists
    field: dict = dc_field(default_factory=dict)       # key -> list
    maps: list = dc_field(default_factory=list)
    initial: dict = dc_field(default_factory=dict)
    stats: dict = dc_field(default_factory=dict)
    probe0: np.ndarray = None                          # pressure at the probe cells at the start
    probes: list = dc_field(default_factory=list)      # pressure at the probe cells at each report step

    def finalize(self):
        self.t = np.asarray(self.t)
        for w in self.wells.values():
            for k in list(w):
                w[k] = np.asarray(w[k])
        for k in list(self.field):
            self.field[k] = np.asarray(self.field[k])
        return self


class Simulator:
    def __init__(self, grid, pvt, relperm, wells, init, cr=0.0, p_ref=0.0, aquifer=None, options=None):
        self.grid, self.pvt, self.rp = grid, pvt, relperm
        self.wells = wells
        self.aquifer = aquifer
        self.opts = options or SimOptions()
        self.cr, self.p_ref = cr, p_ref
        self.n = grid.n
        self.nw = len(wells)
        self.N = 3 * self.n + self.nw
        self.init = init

        # perforation arrays
        if self.nw:
            self.pcell = np.concatenate([w.cells for w in wells])
            self.pwell = np.concatenate([np.full(len(w.cells), k) for k, w in enumerate(wells)])
            self.pwi = np.concatenate([w.wi for w in wells])
            self.pshut = np.concatenate([w.shut_t if getattr(w, "shut_t", None) is not None
                                         else np.full(len(w.cells), np.inf) for w in wells])
            self.pkeep = np.concatenate([w.shut_keep if getattr(w, "shut_keep", None) is not None
                                         else np.zeros(len(w.cells)) for w in wells])
        else:
            self.pcell = np.zeros(0, np.int64)
            self.pwell = np.zeros(0, np.int64)
            self.pwi = np.zeros(0)
            self.pshut = np.zeros(0)
            self.pkeep = np.zeros(0)
        self.pwi_all = self.pwi.copy()
        self.npf = self.pcell.size
        self.well_prod = np.array([w.is_producer for w in wells], bool)
        self.well_inj_gas = np.array([(not w.is_producer) and w.fluid == "gas" for w in wells], bool)
        self.well_ref = np.array([w.ref_depth for w in wells], float)
        self.perf_dz = grid.depth[self.pcell] - self.well_ref[self.pwell] if self.nw else np.zeros(0)
        self.perf_prod = self.well_prod[self.pwell] if self.nw else np.zeros(0, bool)
        self.perf_inj_w = (~self.perf_prod) & (~self.well_inj_gas[self.pwell]) if self.nw else np.zeros(0, bool)
        self.perf_inj_g = (~self.perf_prod) & self.well_inj_gas[self.pwell] if self.nw else np.zeros(0, bool)
        self._build_pattern()

        ug0 = getattr(init, "ug", None)
        self.state = State(p=init.p.copy(), sw=init.sw.copy(), x=init.x.copy(), sat=init.sat.copy(),
                           bhp=np.array([init.p[w.cells].mean() for w in wells]) if self.nw else np.zeros(0),
                           ug=None if ug0 is None else ug0.copy())
        self.has_rv = bool(getattr(pvt, "has_rv", False))
        # surface densities per cell (PVT regions may differ)
        self.rho_w_sc, self.rho_o_sc, self.rho_g_sc = (np.broadcast_to(np.asarray(getattr(pvt, a), float), (grid.n,))
                                                       for a in ("rho_w_sc", "rho_o_sc", "rho_g_sc"))
        self.cum = {k: np.zeros(self.nw) for k in ("oil", "water", "gas", "water_inj", "gas_inj")}
        self.shut_by_econ = set()
        self._prev_open = np.zeros(self.nw, bool)
        self._fast_lu = True
        self._fast_fail = 0
        self._bhp_init = np.zeros(self.nw, bool)
        self.newton_total = 0
        self.steps_total = 0
        self.cuts_total = 0

    # ================================================================ pattern
    def _build_pattern(self):
        n, nf, npf = self.n, self.grid.nf, self.npf
        L, R = self.grid.L, self.grid.R
        cells = np.arange(n)
        rows, cols = [], []
        for e in range(3):
            for v in range(3):
                rows.append(3 * cells + e); cols.append(3 * cells + v)
        for e in range(3):
            for v in range(3):
                rows += [3 * L + e, 3 * R + e, 3 * L + e, 3 * R + e]
                cols += [3 * L + v, 3 * L + v, 3 * R + v, 3 * R + v]
        if npf:
            pc, pw = self.pcell, self.pwell
            for e in range(3):
                for v in range(3):
                    rows.append(3 * pc + e); cols.append(3 * pc + v)
                rows.append(3 * pc + e); cols.append(3 * n + pw)
            for v in range(3):
                rows.append(3 * n + pw); cols.append(3 * pc + v)
            rows.append(3 * n + pw); cols.append(3 * n + pw)
        if self.nw:
            rows.append(3 * n + np.arange(self.nw)); cols.append(3 * n + np.arange(self.nw))
        if self.aquifer is not None:
            ac = self.aquifer.cells
            for v in range(3):
                rows.append(3 * ac); cols.append(3 * ac + v)
        rows = np.concatenate(rows).astype(np.int64)
        cols = np.concatenate(cols).astype(np.int64)
        N = self.N
        keys = rows * N + cols
        uniq, inv = np.unique(keys, return_inverse=True)
        self._inv = inv
        self._nnz = uniq.size
        r_u = uniq // N
        self._indices = (uniq % N).astype(np.int64)
        self._indptr = np.concatenate([[0], np.cumsum(np.bincount(r_u, minlength=N))]).astype(np.int64)

    # ============================================================= properties
    def props(self, p, sw, x, sat, ug=None):
        pvt, rp = self.pvt, self.rp
        if ug is None:
            ug = np.zeros(np.shape(ad.value(p)), bool)
        sg = ad.where(sat, x, ad.where(ug, 1.0 - sw, 0.0 * sw))
        rs = ad.where(sat | ug, pvt.rs_sat(p), x)
        so = 1.0 - sw - sg
        bo, muo = pvt.oil(p, rs, sat | ug)
        bw, muw = pvt.water(p)
        if self.has_rv:
            rv = ad.where(ug, x, pvt.rv_sat(p))
            bg, mug = pvt.gas(p, rv)
        else:
            rv = 0.0
            bg, mug = pvt.gas(p)
        krw, kro, krg = rp.evaluate(sw, sg)
        pv = self.grid.pv0 * ad.exp(self.cr * (p - self.p_ref))
        return dict(sg=sg, rs=rs, rv=rv, so=so, bo=bo, bw=bw, bg=bg, muo=muo, muw=muw, mug=mug,
                    krw=krw, kro=kro, krg=krg, pv=pv,
                    mw=pv * sw * bw, mo=pv * (so * bo + rv * sg * bg), mg=pv * (sg * bg + rs * so * bo))

    def _props(self, s):
        return self.props(s.p, s.sw, s.x, s.sat, s.ug)

    def masses(self, s):
        pr = self._props(s)
        return pr["mw"], pr["mo"], pr["mg"], pr

    # ========================================================== well helpers
    def _well_density(self, s):
        """Explicit wellbore fluid density per well (kg/m3) for the hydrostatic head."""
        if not self.nw:
            return np.zeros(0)
        pr = self._props(s)
        c = self.pcell
        lw = pr["krw"][c] / pr["muw"][c]
        lo = pr["kro"][c] / pr["muo"][c]
        lg = pr["krg"][c] / pr["mug"][c]
        rho_w, rho_o, rho_g = self.rho_w_sc[c], self.rho_o_sc[c], self.rho_g_sc[c]
        rw = rho_w * pr["bw"][c]
        ro = (rho_o + rho_g * pr["rs"][c]) * pr["bo"][c]
        rg = (rho_g + rho_o * np.broadcast_to(pr["rv"], s.p.shape)[c]) * pr["bg"][c]
        lt = lw + lo + lg + 1e-12
        rho_mix = (lw * rw + lo * ro + lg * rg) / lt
        rho_inj = np.where(self.perf_inj_g, rg, rw)
        rho = np.where(self.perf_prod, rho_mix, rho_inj)
        wgt = self.pwi * lt
        num = np.bincount(self.pwell, wgt * rho, minlength=self.nw)
        den = np.bincount(self.pwell, wgt, minlength=self.nw)
        return num / np.maximum(den, 1e-30)

    def _set_controls(self, controls):
        nw = self.nw
        self.c_open = np.zeros(nw, bool)
        self.c_rate = np.zeros(nw, bool)          # currently rate-controlled
        self.c_target = np.zeros(nw)
        self.c_limit = np.zeros(nw)
        self.c_coef = np.zeros((3, nw))           # (oil, water, gas) weights of the controlled rate
        self.s_rate = np.zeros(nw, bool)          # scheduled as rate control
        self.s_target = np.zeros(nw)
        for k, w in enumerate(self.wells):
            c = controls.get(w.name)
            if c is None or not c.open or w.name in self.shut_by_econ:
                continue
            self.c_open[k] = True
            if c.mode == "bhp":
                self.c_target[k] = c.target
                self.c_limit[k] = c.target
            else:
                if w.is_producer:
                    coef = RATE_COEF[c.mode]
                else:
                    coef = (0.0, 0.0, -1.0) if w.fluid == "gas" else (0.0, -1.0, 0.0)
                self.c_coef[:, k] = coef
                self.c_rate[k] = True
                self.s_rate[k] = True
                self.c_target[k] = c.target
                self.s_target[k] = c.target
                lim = c.bhp_limit
                if lim is None:
                    lim = 1.01325 if w.is_producer else 1e4
                self.c_limit[k] = lim
                if c.target <= 0.0:
                    self.c_open[k] = False

    # ============================================================== assembly
    def assemble(self, s, m0, dt, head, need_jac=True):
        n = self.n
        p, sw, x = AD.variables([s.p, s.sw, s.x])
        bhp = AD(s.bhp.copy(), {"W": np.ones((1, self.nw))})
        pr = self.props(p, sw, x, s.sat, s.ug)
        acc = [(pr["mw"] - m0[0]) / dt, (pr["mo"] - m0[1]) / dt, (pr["mg"] - m0[2]) / dt]

        lw = pr["krw"] / pr["muw"]
        lo = pr["kro"] / pr["muo"]
        lg = pr["krg"] / pr["mug"]
        bw, bo, bg, rs, rv = pr["bw"], pr["bo"], pr["bg"], pr["rs"], pr["rv"]
        rho_w = self.rho_w_sc * bw
        rho_o = (self.rho_o_sc + self.rho_g_sc * rs) * bo
        rho_g = (self.rho_g_sc + self.rho_o_sc * rv) * bg
        pcow = self.rp.pcow(sw)
        pcog = self.rp.pcog(pr["sg"])

        g = self.grid
        L, R, T, dzf = g.L, g.R, g.trans, g.dz_face

        def fl(a):
            return ad.take(a, L, {"C": "L"})

        def fr(a):
            return ad.take(a, R, {"C": "R"})

        def pot(pp, rho):
            return fl(pp) - fr(pp) - (GRAVITY * 0.5 * dzf) * (fl(rho) + fr(rho))

        def up(q, dphi):
            return ad.where(ad.value(dphi) >= 0.0, fl(q), fr(q))

        dw = pot(p - pcow, rho_w)
        do = pot(p, rho_o)
        dg = pot(p + pcog, rho_g)
        F = [T * (up(lw * bw, dw) * dw),
             T * (up(lo * bo, do) * do + up(lg * bg * rv, dg) * dg) if self.has_rv else T * (up(lo * bo, do) * do),
             T * (up(lg * bg, dg) * dg + up(lo * bo * rs, do) * do)]

        Rc = [acc[e].val + np.bincount(L, F[e].val, minlength=n) - np.bincount(R, F[e].val, minlength=n)
              for e in range(3)]

        info = {"pr": pr}
        # ---------------------------------------------------------- wells
        Ew = np.zeros(self.nw)
        if self.npf:
            c, wk = self.pcell, self.pwell
            pc = ad.take(p, c)
            pperf = ad.take(bhp, wk) + head[wk] * self.perf_dz
            dp = pc - pperf
            dpv = dp.val
            op = self.c_open[wk]
            mprod = self.perf_prod & op & (dpv > 0.0)
            minj_w = self.perf_inj_w & op & (dpv < 0.0)
            minj_g = self.perf_inj_g & op & (dpv < 0.0)
            wi = self.pwi
            lw_p, lo_p, lg_p = ad.take(lw, c), ad.take(lo, c), ad.take(lg, c)
            bw_p, bo_p, bg_p, rs_p = ad.take(bw, c), ad.take(bo, c), ad.take(bg, c), ad.take(rs, c)
            lt_p = lw_p + lo_p + lg_p
            qw = ad.where(mprod, wi * lw_p * bw_p * dp, ad.where(minj_w, wi * lt_p * bw_p * dp, 0.0 * dp))
            if self.has_rv:
                # produced gas carries its vaporised oil; injected gas is dry
                rv_p = ad.take(rv, c)
                qo = ad.where(mprod, wi * (lo_p * bo_p + lg_p * bg_p * rv_p) * dp, 0.0 * dp)
                pvt_c = self.pvt.subset(c) if hasattr(self.pvt, "subset") else self.pvt
                bg_inj = pvt_c.gas(ad.take(p, c), 0.0 * rv_p)[0]
            else:
                qo = ad.where(mprod, wi * lo_p * bo_p * dp, 0.0 * dp)
                bg_inj = bg_p
            qg = ad.where(mprod, wi * (lg_p * bg_p + lo_p * bo_p * rs_p) * dp,
                          ad.where(minj_g, wi * lt_p * bg_inj * dp, 0.0 * dp))
            q = [qw, qo, qg]
            for e in range(3):
                Rc[e] = Rc[e] + np.bincount(c, q[e].val, minlength=n)
            co, cw_, cg = self.c_coef[0][wk], self.c_coef[1][wk], self.c_coef[2][wk]
            ctl = qo * co + qw * cw_ + qg * cg
            rate_w = np.bincount(wk, ctl.val, minlength=self.nw)
            Ew = np.where(self.c_rate & self.c_open, rate_w - self.c_target,
                          np.where(self.c_open, s.bhp - self.c_target, 0.0))
            info.update(qw=qw.val, qo=qo.val, qg=qg.val, rate_w=rate_w)
        # -------------------------------------------------------- aquifer
        if self.aquifer is not None:
            ac = self.aquifer.cells
            q_res = self.aquifer.influx_res(ad.take(p, ac), dt)
            # water leaving to the aquifer (backflow) is upwinded on the reservoir cell: it moves only as far as the
            # cell's water is mobile, so the aquifer cannot pull a cell below its residual water
            mob = ad.take(pr["krw"], ac) * (1.0 / np.maximum(np.broadcast_to(self.rp.krw_max, (n,))[ac], 1e-12))
            q_res = ad.where(q_res.val < 0.0, q_res * mob, q_res)
            qaq = q_res * ad.take(bw, ac)
            Rc[0] = Rc[0] - np.bincount(ac, qaq.val, minlength=n)
            info["aq_res"] = q_res.val

        Rv = np.empty(self.N)
        Rv[0:3 * n:3], Rv[1:3 * n:3], Rv[2:3 * n:3] = Rc
        Rv[3 * n:] = Ew
        if not need_jac:
            return Rv, None, info

        # -------------------------------------------------------- Jacobian
        nf = g.nf
        vals = []
        for e in range(3):
            J = jac_block(acc[e], "C", 3, n)
            vals.extend([J[0], J[1], J[2]])
        for e in range(3):
            JL = jac_block(F[e], "L", 3, nf)
            JR = jac_block(F[e], "R", 3, nf)
            for v in range(3):
                vals.extend([JL[v], -JL[v], JR[v], -JR[v]])
        if self.npf:
            npf = self.npf
            for e in range(3):
                JC = jac_block(q[e], "C", 3, npf)
                vals.extend([JC[0], JC[1], JC[2], jac_block(q[e], "W", 1, npf)[0]])
            msk = (self.c_rate & self.c_open)[wk].astype(float)
            JC = jac_block(ctl, "C", 3, npf)
            vals.extend([JC[0] * msk, JC[1] * msk, JC[2] * msk, jac_block(ctl, "W", 1, npf)[0] * msk])
        if self.nw:
            # BHP / shut wells: d(bhp - target)/d(bhp) = 1.  Rate wells: tiny negative
            # regularisation so the matrix stays non-singular if no perforation flows.
            rate = self.c_rate & self.c_open
            vals.append(np.where(rate, -1e-6 * np.maximum(np.abs(self.c_target), 1.0), 1.0))
        if self.aquifer is not None:
            JA = jac_block(qaq, "C", 3, len(ac))
            vals.extend([-JA[0], -JA[1], -JA[2]])
        data = np.bincount(self._inv, weights=np.concatenate(vals), minlength=self._nnz)
        J = sp.csr_matrix((data, self._indices, self._indptr), shape=(self.N, self.N))
        return Rv, J, info

    # ======================================================== convergence
    def _converged(self, Rv, info, dt):
        n = self.n
        pr = info["pr"]
        pv = ad.value(pr["pv"])
        B = [np.mean(1.0 / ad.value(pr["bw"])), np.mean(1.0 / ad.value(pr["bo"])), np.mean(1.0 / ad.value(pr["bg"]))]
        cnv = max(np.max(np.abs(Rv[e:3 * n:3]) * B[e] * dt / pv) for e in range(3))
        mb = max(abs(np.sum(Rv[e:3 * n:3])) * B[e] * dt / np.sum(pv) for e in range(3))
        ok = cnv < self.opts.cnv_tol and mb < self.opts.mb_tol
        if self.nw:
            ew = np.abs(Rv[3 * n:])
            tol = np.where(self.c_rate, 1e-6 * np.maximum(np.abs(self.c_target), 1.0), 1e-4)
            ok = ok and bool(np.all(ew <= tol))
        return ok, cnv, mb

    # ============================================================== update
    def _apply_update(self, s, dx):
        n, o = self.n, self.opts
        dp = dx[0:3 * n:3]
        dsw = dx[1:3 * n:3]
        dxx = dx[2:3 * n:3].copy()
        lim = o.dp_max_rel * np.maximum(s.p, 1.0)
        dp = np.clip(dp, -lim, lim)
        dsg = np.where(s.sat, dxx, np.where(s.ug, -dsw, 0.0))
        m = np.maximum(np.abs(dsw), np.abs(dsg))
        f = np.where(m > o.ds_max, o.ds_max / np.maximum(m, 1e-30), 1.0)
        dsw = dsw * f
        dxx = np.where(s.sat, dxx * f, dxx)
        rs_lim = 0.25 * np.maximum(self.pvt.rs_sat(s.p), 1.0)
        dxx = np.where(s.sat | s.ug, dxx, np.clip(dxx, -rs_lim, rs_lim))
        if self.has_rv:
            rv_lim = 0.25 * np.maximum(self.pvt.rv_sat(s.p), 1e-9)
            dxx = np.where(s.ug, np.clip(dxx, -rv_lim, rv_lim), dxx)
        s.p = np.maximum(s.p + dp, 1.0)
        s.sw = np.clip(s.sw + dsw, 0.0, 1.0)
        s.x = s.x + dxx
        if self.nw:
            db = dx[3 * n:]
            blim = 0.3 * np.maximum(s.bhp, 10.0)
            s.bhp = np.maximum(s.bhp + np.clip(db, -blim, blim), 1.0)

    def _switch_states(self, s):
        pvt = self.pvt
        rs_sat = pvt.rs_sat(s.p)
        sg = np.where(s.sat, s.x, 0.0)
        so = 1.0 - s.sw - sg
        changed = False
        if self.has_rv:
            rv_sat = pvt.rv_sat(s.p)
            # oil vanishes from a saturated cell -> undersaturated gas, carrying Rv_sat
            g1 = s.sat & (s.x > 1e-6) & (so < 0.0)
            # an undersaturated gas reaches its dew point -> saturated, no oil yet
            g2 = s.ug & (s.x > rv_sat * (1.0 + 1e-6))
            # an undersaturated gas cell without gas (water only): Rv would act on nothing
            g3 = s.ug & (1.0 - s.sw <= 1e-6)
            if g1.any():
                s.sat[g1], s.ug[g1] = False, True
                s.x[g1] = rv_sat[g1]
                changed = True
            if (g2 | g3).any():
                s.ug[g2 | g3], s.sat[g2 | g3] = False, True
                s.x[g2 | g3] = np.maximum(1.0 - s.sw[g2 | g3], 0.0)
                changed = True
            s.x = np.where(s.ug, np.maximum(s.x, 0.0), s.x)
            sg = np.where(s.sat, s.x, 0.0)
            so = 1.0 - s.sw - sg
        # gas disappears -> undersaturated (only where there is oil to carry Rs)
        m1 = s.sat & (s.x < 0.0) & (so > 1e-6)
        if m1.any():
            s.sat[m1] = False
            s.x[m1] = rs_sat[m1]
            changed = True
        m2 = s.sat & (s.x < 0.0)
        s.x[m2] = 0.0
        # gas appears -> saturated
        m3 = (~s.sat) & (~s.ug) & (s.x > rs_sat * (1.0 + 1e-6))
        if m3.any():
            s.sat[m3] = True
            s.x[m3] = 0.0
            changed = True
        # no oil left in an undersaturated cell: Rs would no longer affect any equation
        # (zero Jacobian column), so carry Sg (= 0) as the third unknown instead
        so = 1.0 - s.sw - np.where(s.sat, s.x, 0.0)
        m4 = (~s.sat) & (~s.ug) & (so <= 1e-6)
        if m4.any():
            s.sat[m4] = True
            s.x[m4] = 0.0
            changed = True
        s.x = np.where(~s.sat & ~s.ug, np.maximum(s.x, 0.0), s.x)
        # keep Sw + Sg <= 1
        over = s.sat & (s.sw + s.x > 1.0)
        s.x[over] = 1.0 - s.sw[over]
        return changed

    def _perf_drawdown_bounds(self, s, head):
        pp = s.p[self.pcell] - head[self.pwell] * self.perf_dz
        pmax = np.full(self.nw, -np.inf)
        pmin = np.full(self.nw, np.inf)
        np.maximum.at(pmax, self.pwell, pp)
        np.minimum.at(pmin, self.pwell, pp)
        return pmax, pmin

    def _check_well_limits(self, s, head):
        if not self.nw:
            return False
        changed = False
        pmax, pmin = self._perf_drawdown_bounds(s, head)
        for k in range(self.nw):
            if not self.c_open[k]:
                continue
            prod = self.well_prod[k]
            if self.c_rate[k]:
                if prod and s.bhp[k] < self.c_limit[k]:
                    self.c_rate[k] = False
                    self.c_target[k] = self.c_limit[k]
                    s.bhp[k] = self.c_limit[k]
                    changed = True
                elif (not prod) and s.bhp[k] > self.c_limit[k]:
                    self.c_rate[k] = False
                    self.c_target[k] = self.c_limit[k]
                    s.bhp[k] = self.c_limit[k]
                    changed = True
                # keep a rate-controlled well flowing (non-zero derivative w.r.t. BHP),
                # but only once no perforation flows at all: a small target on a
                # high-productivity gas well needs a draw-down far below a millibar,
                # and a fixed margin would hold the BHP away from that solution.
                # Rate is linear in BHP, so Newton reaches it from here.
                elif prod and s.bhp[k] >= pmax[k]:
                    s.bhp[k] = pmax[k] - _FLOW_MARGIN * max(pmax[k], 1.0)
                elif (not prod) and s.bhp[k] <= pmin[k]:
                    s.bhp[k] = pmin[k] + _FLOW_MARGIN * max(pmin[k], 1.0)
        return changed

    def _recheck_bhp_wells(self, s, info):
        """A well switched to BHP whose rate now exceeds its target goes back to rate control."""
        changed = False
        if not self.npf:
            return False
        for k in range(self.nw):
            if self.c_open[k] and self.s_rate[k] and not self.c_rate[k] and self._flips[k] < 2:
                m = self.pwell == k
                coef = self.c_coef[:, k]
                rate = (coef[0] * info["qo"][m].sum() + coef[1] * info["qw"][m].sum() + coef[2] * info["qg"][m].sum())
                if rate > self.s_target[k] * (1.0 + 1e-6):
                    self.c_rate[k] = True
                    self.c_target[k] = self.s_target[k]
                    self._flips[k] += 1
                    changed = True
        return changed

    # ======================================================== linear solver
    def _linear_solve(self, J, Rv):
        """Sparse LU.  The Jacobian is structurally symmetric, so a symmetric
        minimum-degree ordering without pivoting is ~2.5x faster; its accuracy is
        checked and we fall back to partial pivoting (COLAMD) when needed."""
        Jc = J.tocsc()
        if self._fast_lu:
            try:
                lu = spla.splu(Jc, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                               options={"SymmetricMode": True})
                dx = lu.solve(-Rv)
                if np.all(np.isfinite(dx)) and np.max(np.abs(J @ dx + Rv)) <= 1e-8 * max(np.max(np.abs(Rv)), 1e-30):
                    return dx
            except RuntimeError:
                pass
            self._fast_fail += 1
            if self._fast_fail > 20:
                self._fast_lu = False         # this model does not like it; stop trying
        try:
            dx = spla.splu(Jc, permc_spec="COLAMD").solve(-Rv)
        except RuntimeError:
            return None
        return dx if np.all(np.isfinite(dx)) else None

    # ============================================================== Newton
    def _newton(self, s, dt):
        m0w, m0o, m0g, _ = self.masses(s)
        m0 = (m0w, m0o, m0g)
        head = GRAVITY * self._well_density(s)
        self._flips = np.zeros(self.nw, int)
        # sensible starting BHP for wells that were shut or just opened
        if self.nw:
            pmax, pmin = self._perf_drawdown_bounds(s, head)
            for k in range(self.nw):
                if self._bhp_init[k] and self.c_open[k]:
                    if self.c_rate[k]:
                        s.bhp[k] = pmax[k] - 5.0 if self.well_prod[k] else pmin[k] + 5.0
                    else:
                        s.bhp[k] = self.c_target[k]
            self._check_well_limits(s, head)
        switched = False
        for it in range(self.opts.max_newton):
            Rv, J, info = self.assemble(s, m0, dt, head)
            if not np.all(np.isfinite(Rv)):
                return False, it, None
            ok, cnv, mb = self._converged(Rv, info, dt)
            if ok and not switched:
                if self._recheck_bhp_wells(s, info):
                    switched = True
                    continue
                return True, it, info
            dx = self._linear_solve(J, Rv)
            if dx is None:
                return False, it, None
            if not np.all(np.isfinite(dx)):
                return False, it, None
            self._apply_update(s, dx)
            sw1 = self._switch_states(s)
            sw2 = self._check_well_limits(s, head)
            switched = sw1 or sw2
            if self.opts.verbose:
                print("    it %2d  cnv %.2e  mb %.2e" % (it, cnv, mb))
        return False, self.opts.max_newton, None

    # ============================================================= running
    def run(self, schedule, econ=None, progress=None):
        """Run a list of ReportStep objects.  `econ`: dict of economic limits applied
        to producers during forecast steps (min_oil_rate, max_water_cut,
        min_gas_rate, max_wgr), all in internal units."""
        res = Results(well_names=[w.name for w in self.wells])
        for w in self.wells:
            res.wells[w.name] = {k: [] for k in ("oil_rate", "water_rate", "gas_rate", "water_inj", "gas_inj",
                                                 "bhp", "open", "cum_oil", "cum_water", "cum_gas") + INFLOW_KEYS}
        keys = ("oil_rate", "water_rate", "gas_rate", "water_inj", "gas_inj", "cum_oil", "cum_water", "cum_gas",
                "cum_water_inj", "cum_gas_inj", "pressure", "pressure_pv", "oip", "oip_vap", "gip_free", "gip_sol",
                "wip", "aquifer_influx", "aquifer_pressure", "mb_error_oil", "mb_error_gas")
        res.field = {k: [] for k in keys}
        s = self.state
        _, mo, mg, pr = self.masses(s)
        self.oip0 = float(np.sum(mo))
        self.gip0 = float(np.sum(mg))
        res.initial = self._inplace(s)
        if self.opts.probe_cells:
            res.probe0 = np.asarray(s.p[np.asarray(self.opts.probe_cells, int)], float).copy()
        if self.opts.store_maps:
            res.maps.append(self._snapshot(s))
        dt = self.opts.dt_init
        t = s.t
        for istep, step in enumerate(schedule):
            # completions shut from a date on (well events): closed for the report steps that start after it
            self.pwi = np.where(t >= self.pshut - 1e-9, self.pkeep * self.pwi_all, self.pwi_all)
            self._set_controls(step.controls)
            cum_start = {k: v.copy() for k, v in self.cum.items()}
            t0 = t
            # wells that open now need a fresh BHP guess
            self._bhp_init = self.c_open & ~self._prev_open
            self._prev_open = self.c_open.copy()
            while t < step.t_end - 1e-9:
                remaining = step.t_end - t
                dt = min(dt, self.opts.dt_max)
                if dt >= remaining:
                    dt = remaining
                elif dt > 0.66 * remaining:
                    dt = 0.5 * remaining
                for cut in range(self.opts.max_cuts + 1):
                    trial = s.copy()
                    ctrl_backup = (self.c_rate.copy(), self.c_target.copy(), self.c_open.copy())
                    ok, its, info = self._newton(trial, dt)
                    self.newton_total += its
                    if ok:
                        break
                    self.c_rate, self.c_target, self.c_open = ctrl_backup
                    self.cuts_total += 1
                    dt *= 0.5
                    if dt < self.opts.dt_min:
                        raise SimulationError("Time step collapsed at t = %.2f days" % t)
                else:
                    raise SimulationError("Newton failed at t = %.2f days" % t)
                # accept step
                self._accumulate(info, dt)
                if self.aquifer is not None:
                    self.aquifer.advance(info["aq_res"], dt)
                dsw = np.max(np.abs(trial.sw - s.sw))
                dsg = np.max(np.abs(trial.sg() - s.sg()))
                dpm = np.max(np.abs(trial.p - s.p))
                trial.t = t + dt
                self.state = s = trial
                t = s.t
                self.steps_total += 1
                if self.opts.max_steps and self.steps_total > self.opts.max_steps:
                    raise SimulationError("More than %d time steps at t = %.2f days (simulation.max_steps)"
                                          % (self.opts.max_steps, t))
                fac = min(2.0, 0.8 * min(self.opts.ds_target / max(dsw, dsg, 1e-8),
                                         self.opts.dp_target / max(dpm, 1e-8)))
                if its > 8:
                    fac = min(fac, 0.7)
                dt = dt * max(fac, 0.3)
                self._bhp_init[:] = False
            self._report(res, s, t, t - t0, cum_start)
            if step.forecast and econ:
                self._apply_econ(res, econ)
            if progress:
                progress(istep, len(schedule), t)
        res.stats = {"newton_iterations": self.newton_total, "time_steps": self.steps_total,
                     "time_step_cuts": self.cuts_total}
        return res.finalize()

    def _accumulate(self, info, dt):
        if not self.npf:
            return
        wk = self.pwell
        qo, qw, qg = info["qo"], info["qw"], info["qg"]
        self.cum["oil"] += np.bincount(wk, np.maximum(qo, 0) * dt, minlength=self.nw)
        self.cum["water"] += np.bincount(wk, np.where(self.perf_prod, qw, 0.0) * dt, minlength=self.nw)
        self.cum["gas"] += np.bincount(wk, np.where(self.perf_prod, qg, 0.0) * dt, minlength=self.nw)
        self.cum["water_inj"] += np.bincount(wk, np.where(self.perf_prod, 0.0, -qw) * dt, minlength=self.nw)
        self.cum["gas_inj"] += np.bincount(wk, np.where(self.perf_prod, 0.0, -qg) * dt, minlength=self.nw)

    def _inplace(self, s):
        pr = self._props(s)
        pv = pr["pv"]
        so, sg, sw = pr["so"], pr["sg"], s.sw
        hc = pv * (1.0 - sw)
        return {
            "oip": float(np.sum(pv * so * pr["bo"])),
            "oip_vap": float(np.sum(pv * sg * pr["bg"] * pr["rv"])),   # oil (condensate) carried by the gas
            "gip_free": float(np.sum(pv * sg * pr["bg"])),
            "gip_sol": float(np.sum(pv * so * pr["bo"] * pr["rs"])),
            "wip": float(np.sum(pv * sw * pr["bw"])),
            "pressure": float(np.sum(s.p * hc) / max(np.sum(hc), 1e-12)),
            "pressure_pv": float(np.sum(s.p * pv) / np.sum(pv)),
            "pv": float(np.sum(pv)),
            "hcpv": float(np.sum(hc)),
        }

    def _snapshot(self, s):
        return {"t": s.t, "p": s.p.astype(np.float32), "sw": s.sw.astype(np.float32),
                "sg": s.sg().astype(np.float32)}

    def well_inflow(self, s):
        """Each well's inflow at state s, as one linear relation q_res = J (p_wb - bhp):

        * J (productivity_index, rm3/day/bar): sum over the perforations of WI * total mobility (krw/muw + kro/muo +
          krg/mug), the reservoir volume rate of the whole stream per bar of drawdown;
        * p_wb (well_block_pressure, bar): the perforations' cell pressures referred to the well's reference depth
          with the wellbore head, weighted by WI * total mobility. With every perforation flowing (no crossflow),
          q_res = J (p_wb - bhp) holds exactly;
        * reservoir_rate (rm3/day) and the flowing oil, water and gas rates (sm3/day): the producing perforations'
          rates at s, as in assemble (not averaged over a step); the oil rate includes the gas's vaporised oil.

        Injectors and wells with no perforation give NaN; a shut producer gives zero rates."""
        nw = self.nw
        out = {k: np.full(nw, np.nan) for k in INFLOW_KEYS}
        if not self.npf:
            return out
        pr = self._props(s)
        head = GRAVITY * self._well_density(s)
        c, wk, wi = self.pcell, self.pwell, self.pwi
        lo = pr["kro"][c] / pr["muo"][c]
        lw = pr["krw"][c] / pr["muw"][c]
        lg = pr["krg"][c] / pr["mug"][c]
        lt = lw + lo + lg
        p_ref = s.p[c] - head[wk] * self.perf_dz
        J = np.bincount(wk, wi * lt, minlength=nw)
        p_wb = np.bincount(wk, wi * lt * p_ref, minlength=nw) / np.maximum(J, 1e-30)
        dp = p_ref - s.bhp[wk]
        flowing = self.perf_prod & self.c_open[wk] & (dp > 0.0)
        flow = np.where(flowing, wi * dp, 0.0)
        bo, bw, bg, rs = pr["bo"][c], pr["bw"][c], pr["bg"][c], pr["rs"][c]
        rv = np.broadcast_to(pr["rv"], s.p.shape)[c]
        rates = {"reservoir_rate": flow * lt, "flowing_oil_rate": flow * (lo * bo + lg * bg * rv),
                 "flowing_water_rate": flow * lw * bw, "flowing_gas_rate": flow * (lg * bg + lo * bo * rs)}
        producer = self.well_prod
        out["productivity_index"] = np.where(producer, J, np.nan)
        out["well_block_pressure"] = np.where(producer, p_wb, np.nan)
        for k, v in rates.items():
            out[k] = np.where(producer, np.bincount(wk, v, minlength=nw), np.nan)
        return out

    def _report(self, res, s, t, span, cum_start):
        res.t.append(t)
        span = max(span, 1e-12)
        inflow = self.well_inflow(s)
        for k, w in enumerate(self.wells):
            d = res.wells[w.name]
            for key in INFLOW_KEYS:
                d[key].append(float(inflow[key][k]))
            qg_w = (self.cum["gas"][k] - cum_start["gas"][k]) / span
            d["oil_rate"].append((self.cum["oil"][k] - cum_start["oil"][k]) / span)
            # water vapour in the produced gas condenses at surface: reported with the water (w.vapour_wgr)
            d["water_rate"].append((self.cum["water"][k] - cum_start["water"][k]) / span + w.vapour_wgr * qg_w)
            d["gas_rate"].append(qg_w)
            d["water_inj"].append((self.cum["water_inj"][k] - cum_start["water_inj"][k]) / span)
            d["gas_inj"].append((self.cum["gas_inj"][k] - cum_start["gas_inj"][k]) / span)
            d["bhp"].append(s.bhp[k] if self.c_open[k] else np.nan)
            d["open"].append(bool(self.c_open[k]))
            d["cum_oil"].append(self.cum["oil"][k])
            d["cum_water"].append(self.cum["water"][k] + w.vapour_wgr * self.cum["gas"][k])
            d["cum_gas"].append(self.cum["gas"][k])
        f = res.field
        tot = {k: float(np.sum(v)) for k, v in self.cum.items()}
        tot0 = {k: float(np.sum(v)) for k, v in cum_start.items()}
        f["oil_rate"].append((tot["oil"] - tot0["oil"]) / span)
        vap = np.array([w.vapour_wgr for w in self.wells])
        vap_cum, vap_cum0 = float(np.sum(vap * self.cum["gas"])), float(np.sum(vap * cum_start["gas"]))
        f["water_rate"].append((tot["water"] - tot0["water"] + vap_cum - vap_cum0) / span)
        f["gas_rate"].append((tot["gas"] - tot0["gas"]) / span)
        f["water_inj"].append((tot["water_inj"] - tot0["water_inj"]) / span)
        f["gas_inj"].append((tot["gas_inj"] - tot0["gas_inj"]) / span)
        f["cum_oil"].append(tot["oil"])
        f["cum_water"].append(tot["water"] + vap_cum)
        f["cum_gas"].append(tot["gas"])
        f["cum_water_inj"].append(tot["water_inj"])
        f["cum_gas_inj"].append(tot["gas_inj"])
        ip = self._inplace(s)
        for k in ("pressure", "pressure_pv", "oip", "oip_vap", "gip_free", "gip_sol", "wip"):
            f[k].append(ip[k])
        f["aquifer_influx"].append(self.aquifer.We if self.aquifer is not None else 0.0)
        f["aquifer_pressure"].append(self.aquifer.pa if self.aquifer is not None else np.nan)
        f["mb_error_oil"].append((self.oip0 - ip["oip"] - ip["oip_vap"] - tot["oil"]) / max(self.oip0, 1e-12)
                                 if self.oip0 > 1e-6 * max(self.gip0, 1.0) else 0.0)
        f["mb_error_gas"].append((self.gip0 - ip["gip_free"] - ip["gip_sol"] - tot["gas"] + tot["gas_inj"])
                                 / max(self.gip0, 1e-12))
        if self.opts.probe_cells:
            res.probes.append(np.asarray(s.p[np.asarray(self.opts.probe_cells, int)], float).copy())
        if self.opts.store_maps:
            res.maps.append(self._snapshot(s))

    def _apply_econ(self, res, econ):
        for k, w in enumerate(self.wells):
            if not w.is_producer or w.name in self.shut_by_econ:
                continue
            d = res.wells[w.name]
            if not d["open"][-1]:
                continue
            qo, qw, qg = d["oil_rate"][-1], d["water_rate"][-1], d["gas_rate"][-1]
            reasons = []
            if econ.get("min_oil_rate") is not None and qo < econ["min_oil_rate"]:
                reasons.append("oil rate")
            if econ.get("max_water_cut") is not None and qo + qw > 0 and qw / (qo + qw) > econ["max_water_cut"]:
                reasons.append("water cut")
            if econ.get("min_gas_rate") is not None and qg < econ["min_gas_rate"]:
                reasons.append("gas rate")
            if econ.get("max_wgr") is not None and qg > 0 and qw / qg > econ["max_wgr"]:
                reasons.append("water-gas ratio")
            if qo + qw + qg <= 0.0:
                reasons.append("no flow")
            if reasons:
                self.shut_by_econ.add(w.name)
