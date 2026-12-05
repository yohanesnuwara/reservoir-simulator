"""Does resim with vaporised oil reproduce the equation of state its tables came from?

One cell of the gas at its dew point, over connate water, depleted through a well at a constant gas rate: the
condensate stays below its critical saturation, so the cell is a constant volume depletion. Its liquid dropout
So / (1 - Sw) is compared with the EOS CVD, and its producing condensate-gas ratio with the table's saturated Rv.

    python run.py cvd-check TABLES [--cvd FILE] [--dew-point BAR] [--oil-density KG_M3] [--gas-density KG_M3]
                            [--out DIR]

TABLES is a folder with pvto.csv and pvtg.csv. By default the CVD (p, liquid_dropout: bar, % of the dew-point
volume) is TABLES/cvd.csv and the dew point and surface densities are from TABLES/summary.json (as written by
engineering_toolbox's interfaces/simulation3d/black_oil_tables.py); the options give them otherwise. Writes
resim_cvd_check.json and resim_cvd_check.png into --out (default TABLES).
"""
import csv
import json
import os

import numpy as np

from .model import build_model
from .simulator import ReportStep
from .wells import Control


def read_table(path):
    with open(path) as f:
        rows = [r for r in csv.reader(line for line in f if not line.startswith("#"))]
    return {h: np.array([float(r[i]) for r in rows[1:]]) for i, h in enumerate(rows[0])}


def cvd_check(tables, cvd=None, dew_point=None, oil_density=None, gas_density=None, out=None, label=None,
              plot=True):
    """Run the one-cell depletion (module text); returns the comparison and writes it (and a plot) into out."""
    tables = os.path.abspath(tables)
    summary_path = os.path.join(tables, "summary.json")
    summary = json.loads(open(summary_path).read()) if os.path.exists(summary_path) else {}
    p_dew = dew_point if dew_point is not None else summary["dew_point_bara"]
    dens = summary.get("surface_density_kg_m3", {})
    oil_density = oil_density if oil_density is not None else dens["oil"]
    gas_density = gas_density if gas_density is not None else dens["gas"]
    cvd = cvd or os.path.join(tables, "cvd.csv")
    out = out or tables
    cfg = {"units": "metric", "_base_dir": tables,
           "grid": {"nx": 1, "ny": 1, "nz": 1, "dx": 300, "dy": 300, "dz": 20, "top": 2800,
                    "porosity": 0.2, "permx": 50},
           "rock": {"compressibility": 0.0},
           "pvt": {"source": "tables", "oil_table": "pvto.csv", "gas_table": "pvtg.csv",
                   "surface_density": {"oil": oil_density, "gas": gas_density, "water": 1013.2},
                   "water": {"bw": 1.02, "cw": 0.0, "muw": 0.32, "ref_pressure": 300}},
           "relperm": {"swc": 0.2, "sorw": 0.2, "sorg": 0.15, "sgc": 0.05, "krw_max": 0.3, "kro_max": 0.8,
                       "krg_max": 0.8, "nw": 2, "now": 2, "ng": 2, "nog": 2},
           "initial": {"datum_depth": 2810, "datum_pressure": p_dew, "owc": 2900, "goc": 2900},
           "wells": [{"name": "P", "type": "producer", "i": 1, "j": 1}],
           "simulation": {"dt_max": 30.0}}
    m = build_model(cfg)
    sim = m.simulator(store_maps=True)
    sw0 = float(m.init.sw[0])
    gip = sim._inplace(sim.state)["gip_free"]
    ctl = {"P": Control("grat", gip / 3000.0, 10.0)}
    res = sim.run([ReportStep(float(t), ctl) for t in np.arange(30.0, 3001.0, 30.0)])
    p = np.array([float(mp["p"][0]) for mp in res.maps[1:]])
    so = np.array([1.0 - float(mp["sw"][0]) - float(mp["sg"][0]) for mp in res.maps[1:]])
    drop = 100 * so / (1.0 - sw0)
    eos = read_table(cvd)
    order = np.argsort(eos["p"])
    eos_at = np.interp(p, eos["p"][order], eos["liquid_dropout"][order])
    keep = p > eos["p"].min()
    dev = np.abs(drop - eos_at)[keep]
    result = {"tables": label or tables, "dew_point_bara": p_dew,
              "max_abs_dropout_difference_pct": float(dev.max()),
              "eos_max_dropout_pct": float(eos["liquid_dropout"].max()), "resim_max_dropout_pct": float(drop.max()),
              "mb_error_oil_max": float(np.max(np.abs(res.field["mb_error_oil"]))),
              "mb_error_gas_max": float(np.max(np.abs(res.field["mb_error_gas"]))),
              "final_pressure_bara": float(p[-1])}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "resim_cvd_check.json"), "w") as f:
        f.write(json.dumps(result, indent=1))
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot(eos["p"], eos["liquid_dropout"], "C3", lw=2.5, alpha=0.5, label="EOS CVD (compositional)")
        ax[0].plot(p, drop, "k.", ms=4, label="resim, black oil with Rv (one cell)")
        ax[0].set(xlabel="pressure [bara]", ylabel="liquid dropout [% of V_dew]",
                  title=f"{label or os.path.basename(tables)}: condensate dropout")
        w = res.wells["P"]
        ogr = 1e6 * w["flowing_oil_rate"] / w["flowing_gas_rate"]
        pvtg = read_table(os.path.join(tables, "pvtg.csv"))
        ax[1].plot(pvtg["p"], 1e6 * pvtg["rv_sat"], "C3", lw=2.5, alpha=0.5, label="Rv_sat (table)")
        ax[1].plot(res.field["pressure_pv"], ogr, "k.", ms=4, label="resim producing CGR")
        ax[1].set(xlabel="pressure [bara]", ylabel="Sm3 / 1e6 Sm3", title="Condensate-gas ratio of the produced gas")
        for x in ax:
            x.grid(alpha=0.3)
            x.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "resim_cvd_check.png"), dpi=120)
        plt.close(fig)
    return result
