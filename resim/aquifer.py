"""Fetkovich analytical aquifer (pseudo-steady-state, finite volume).

    Wei   = ct * Vpa * pa_i                (max encroachable water, rm3)
    q_i   = J_i * f * (dpa - dp_i)         (influx into connected cell i, rm3/d)
    f     = (1 - exp(-J pa_i dt / Wei)) / (J pa_i dt / Wei)
    dpa   = pa(t_n) - pa_i     (aquifer pressure drop so far, explicit)
    dp_i  = p_i(t_n+1) - p_i(0)  (cell pressure drop, implicit)
    pa    = pa_i * (1 - We / Wei)

Working with pressure *changes* removes hydrostatic offsets between the
aquifer and connected cells at different depths.
"""
import numpy as np


class FetkovichAquifer:
    def __init__(self, cells, area, J_total, Wei, pa_init, p_cells_init):
        w = area / area.sum()
        self.cells = np.asarray(cells, dtype=np.int64)
        self.J = J_total * w                    # rm3/d/bar per connection
        self.J_total = J_total
        self.Wei = Wei
        self.pa_init = pa_init
        self.p_cells_init = np.asarray(p_cells_init, float)
        self.We = 0.0
        self.pa = pa_init

    def state(self):
        return (self.We, self.pa)

    def set_state(self, s):
        self.We, self.pa = s

    def factor(self, dt):
        x = self.J_total * self.pa_init * dt / self.Wei
        return 1.0 if x < 1e-12 else (1.0 - np.exp(-x)) / x

    def influx_res(self, p_cells, dt):
        """Reservoir-volume influx rates (rm3/d) per connection; p_cells may be AD."""
        dpa = self.pa - self.pa_init
        return self.J * self.factor(dt) * (dpa - (p_cells - self.p_cells_init))

    def advance(self, q_res_values, dt):
        self.We += float(np.sum(q_res_values) * dt)
        self.pa = self.pa_init * (1.0 - self.We / self.Wei)


class MultiAquifer:
    """Several Fetkovich aquifers (e.g. one per region), seen by the simulator as one: the connections of all of
    them in order, each aquifer's influx and depletion its own."""

    def __init__(self, aquifers, names):
        self.aquifers, self.names = list(aquifers), list(names)
        self.cells = np.concatenate([a.cells for a in self.aquifers])
        self._sl = np.cumsum([0] + [a.cells.size for a in self.aquifers])
        self.J_total = float(sum(a.J_total for a in self.aquifers))
        self.vpa = float(sum(a.vpa for a in self.aquifers))
        self.Wei = float(sum(a.Wei for a in self.aquifers))
        self.location = "+".join("%s:%s" % (n, a.location) for n, a in zip(self.names, self.aquifers))

    @property
    def We(self):
        return float(sum(a.We for a in self.aquifers))

    @property
    def pa(self):
        return float(sum(a.pa * a.Wei for a in self.aquifers) / self.Wei)

    def state(self):
        return [a.state() for a in self.aquifers]

    def set_state(self, s):
        for a, x in zip(self.aquifers, s):
            a.set_state(x)

    def influx_res(self, p_cells, dt):
        from . import ad
        parts = [a.influx_res(ad.take(p_cells, np.arange(lo, hi)), dt)
                 for a, lo, hi in zip(self.aquifers, self._sl[:-1], self._sl[1:])]
        return _concat_ad(parts)

    def advance(self, q_res_values, dt):
        for a, lo, hi in zip(self.aquifers, self._sl[:-1], self._sl[1:]):
            a.advance(q_res_values[lo:hi], dt)


def _concat_ad(parts):
    from . import ad
    if not any(isinstance(x, ad.AD) for x in parts):
        return np.concatenate(parts)
    slots = set()
    for x in parts:
        if isinstance(x, ad.AD):
            slots |= set(x.jac)
    jac = {}
    for sl in slots:
        nrow = next(np.shape(y.jac[sl])[0] for y in parts if isinstance(y, ad.AD) and sl in y.jac)
        blocks = []
        for x in parts:
            m = np.size(ad.value(x))
            if isinstance(x, ad.AD) and sl in x.jac:
                blocks.append(np.broadcast_to(x.jac[sl], (nrow, m)))
            else:
                blocks.append(np.zeros((nrow, m)))
        jac[sl] = np.concatenate(blocks, axis=1)
    return ad.AD(np.concatenate([ad.value(x) for x in parts]), jac)


def build_aquifer(cfg, grid, units, p_init, reservoir_pv):
    """`aquifer`: one Fetkovich aquifer (a dict), or a list of them (each with a `name`), e.g. one per region:
        aquifer:
          - {name: south, location: y+, i: [1, 19], pore_volume: 1e8, productivity_index: 100}
          - {name: nord,  location: y+, i: [40, 48], pore_volume: 1e9, productivity_index: 1000}
    `location` is a side of the active cells (bottom, top, x-, x+, y-, y+, edges) or `box`: the active cells inside
    the i / j / k ranges themselves, connected through their horizontal faces (a local source, e.g. behind one well)."""
    if not cfg:
        return None
    if isinstance(cfg, list):
        aqs = [build_aquifer(c, grid, units, p_init, reservoir_pv) for c in cfg]
        keep = [(a, str(c.get("name", "aquifer%d" % k))) for k, (a, c) in enumerate(zip(aqs, cfg)) if a is not None]
        if not keep:
            return None
        return MultiAquifer([a for a, _ in keep], [n for _, n in keep])
    kind = str(cfg.get("type", "fetkovich")).lower()
    if kind in ("none", "", "false"):
        return None
    if kind != "fetkovich":
        raise ValueError("Only aquifer.type = fetkovich is supported")
    loc = str(cfg.get("location", "bottom")).lower()
    if loc == "box":
        # a local source: every active cell in the i / j / k box (all three required) is connected through its
        # horizontal face, e.g. water fed straight into a well's own cells (a "local aquifer" behind one well)
        miss = [ax for ax in ("i", "j", "k") if ax not in cfg]
        if miss:
            raise ValueError("aquifer %r: location 'box' needs i, j and k ranges (missing %s)"
                             % (cfg.get("name", ""), ", ".join(miss)))
        cells = np.arange(grid.n)                  # per-cell arrays hold the active cells only
        area = grid.dx * grid.dy
    else:
        cells, area = grid.boundary_cells(loc)
    # optional filters on the connected cells: 1-based i / j / k ranges and a depth window of the cell centres
    sel = np.ones(cells.size, bool)
    for ax in ("i", "j", "k"):
        if ax in cfg:
            lo, hi = (int(v) for v in cfg[ax])
            idx = getattr(grid, ax)[cells] + 1
            sel &= (idx >= lo) & (idx <= hi)
    L = lambda v: units.to_internal(float(v), "length")
    if "min_depth" in cfg:
        sel &= grid.depth[cells] >= L(cfg["min_depth"])
    if "max_depth" in cfg:
        sel &= grid.depth[cells] <= L(cfg["max_depth"])
    cells, area = cells[sel], area[sel]
    if cells.size == 0:
        raise ValueError("aquifer: no cell left on side %r after the i/j/k/depth filters" % loc)
    if "pore_volume" in cfg:
        vpa = units.to_internal(float(cfg["pore_volume"]), "res_volume")
    else:
        vpa = float(cfg.get("pv_ratio", 10.0)) * reservoir_pv
    ct = units.to_internal(float(cfg.get("compressibility", 6e-6 if units.system == "field" else 8.7e-5)),
                           "compressibility")
    J = units.to_internal(float(cfg["productivity_index"]), "productivity_index")
    pa_init = float(np.average(p_init[cells], weights=area))
    Wei = ct * vpa * pa_init
    aq = FetkovichAquifer(cells, area, J, Wei, pa_init, p_init[cells])
    aq.vpa = vpa
    aq.location = loc
    return aq
