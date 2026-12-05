"""Build a complete simulation model from a configuration dictionary."""
from dataclasses import dataclass

import numpy as np

from .aquifer import build_aquifer
from .equil import equilibrate_regions
from .grid import build_grid
from .pvt import build_pvt
from .relperm import build_relperm
from .simulator import SimOptions, Simulator
from .units import Units
from .wells import build_wells


@dataclass
class Model:
    cfg: dict
    units: Units
    grid: object
    pvt: object
    relperm: object
    init: object
    wells: list
    cr: float
    p_ref: float

    def simulator(self, store_maps=False, verbose=False):
        aq = build_aquifer(self.cfg.get("aquifer"), self.grid, self.units, self.init.p,
                           float(np.sum(self.grid.pv0)))
        so = dict(self.cfg.get("simulation", {}) or {})
        opts = SimOptions(**{k: v for k, v in so.items() if k in SimOptions.__dataclass_fields__})
        opts.store_maps = store_maps
        opts.verbose = verbose
        pts = (self.cfg.get("history", {}) or {}).get("pressure_points")
        if pts:                               # formation-test pressures: record their cells at every report step
            from .history import pressure_points
            opts.probe_cells = tuple(c for _, _, c, _, _, _ in pressure_points(self, self.cfg["history"]))
        return Simulator(self.grid, self.pvt, self.relperm, self.wells, self.init,
                         cr=self.cr, p_ref=self.p_ref, aquifer=aq, options=opts)

    def well(self, name):
        for w in self.wells:
            if w.name == name:
                return w
        raise KeyError(name)


def build_model(cfg):
    units = Units(cfg.get("units", "field"))
    base = cfg.get("_base_dir", ".")
    grid = build_grid(cfg["grid"], units, base)
    p_datum = units.to_internal(float(cfg["initial"]["datum_pressure"]), "pressure")
    pvt_cfg = dict(cfg["pvt"])
    pvt_cfg["_base_dir"] = base
    pvt = build_pvt(pvt_cfg, units, p_max_internal=p_datum * 1.5, grid=grid)
    rp = build_relperm(cfg.get("relperm", {}), units, grid=grid)
    init = equilibrate_regions(grid, pvt, rp, dict(cfg["initial"], _base_dir=base), units)
    wells = build_wells(cfg.get("wells", []), grid, units, start_date=cfg.get("start_date"))
    rock = cfg.get("rock", {}) or {}
    cr = units.to_internal(float(rock.get("compressibility", 0.0)), "compressibility")
    p_ref = units.to_internal(float(rock.get("ref_pressure", cfg["initial"]["datum_pressure"])), "pressure")
    return Model(cfg=cfg, units=units, grid=grid, pvt=pvt, relperm=rp, init=init, wells=wells, cr=cr, p_ref=p_ref)
