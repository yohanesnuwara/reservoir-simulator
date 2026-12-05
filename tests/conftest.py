import copy
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

BASE_OIL = {
    "units": "field",
    "grid": {"nx": 4, "ny": 3, "nz": 2, "dx": 300, "dy": 300, "dz": [40, 40], "top": 7000,
             "structure": {"type": "dip", "dip_x_deg": 2.0},
             "porosity": 0.2, "permx": [200, 80], "kv_kh": 0.2},
    "rock": {"compressibility": 4e-6, "ref_pressure": 3500},
    "pvt": {"source": "correlations", "api": 35, "gas_gravity": 0.75, "temperature": 180, "pb": 3000},
    "relperm": {"swc": 0.2, "sorw": 0.25, "sorg": 0.1, "sgc": 0.05, "krw_max": 0.4, "kro_max": 0.9,
                "krg_max": 0.8, "nw": 2.5, "now": 2.0, "ng": 2.0, "nog": 2.5,
                "pcow_max": 5.0, "pcog_max": 2.0},
    "initial": {"datum_depth": 7040, "datum_pressure": 3000, "owc": 7070, "goc": 7015},
    "aquifer": {"type": "fetkovich", "location": "bottom", "pv_ratio": 5, "productivity_index": 10},
    "wells": [{"name": "P1", "type": "producer", "i": 2, "j": 2, "perforations": [1, 2]},
              {"name": "I1", "type": "injector", "i": 4, "j": 3, "perforations": [2]},
              {"name": "G1", "type": "injector", "fluid": "gas", "i": 1, "j": 1, "perforations": [1]}],
}


def oil_config(**over):
    c = copy.deepcopy(BASE_OIL)
    for k, v in over.items():
        c[k] = v
    return c
