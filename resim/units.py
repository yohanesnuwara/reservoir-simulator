"""Unit handling.

Internally the simulator works in a consistent "practical metric" system
(the same one used by most commercial black-oil simulators in METRIC mode):

    pressure        bar
    length / depth  m
    permeability    mD
    time            day
    viscosity       cP
    liquid volume   sm3 (surface) / rm3 (reservoir)
    gas volume      sm3
    density         kg/m3
    Rs (GOR)        sm3/sm3
    Bo, Bw          rm3/sm3
    Bg              rm3/sm3
    compressibility 1/bar
    temperature     degC
    rates           sm3/day

Inputs and outputs can be given in FIELD units (psia, ft, STB, Mscf, ...)
or METRIC units. Conversion happens only at the input/output boundary.
"""

PSI_TO_BAR = 0.0689475729
FT_TO_M = 0.3048
STB_TO_SM3 = 0.158987294928
SCF_TO_SM3 = 0.028316846592
MSCF_TO_SM3 = 28.316846592
LBFT3_TO_KGM3 = 16.0184633740

# Darcy constant for: q[m3/day] = C * k[mD] * A[m2] * dp[bar] / (mu[cP] * L[m])
DARCY = 0.00852702
# gravity: dp[bar] = G * rho[kg/m3] * dz[m]
GRAVITY = 9.80665e-5

# factor that converts a FIELD quantity to the internal unit
_FIELD = {
    "pressure": PSI_TO_BAR,                      # psia -> bar
    "pressure_diff": PSI_TO_BAR,
    "length": FT_TO_M,                           # ft -> m
    "oil_rate": STB_TO_SM3,                      # STB/d -> sm3/d
    "water_rate": STB_TO_SM3,                    # STB/d -> sm3/d
    "liquid_rate": STB_TO_SM3,
    "gas_rate": MSCF_TO_SM3,                     # Mscf/d -> sm3/d
    "oil_volume": STB_TO_SM3,                    # STB -> sm3
    "water_volume": STB_TO_SM3,
    "gas_volume": MSCF_TO_SM3,                   # Mscf -> sm3
    "res_volume": STB_TO_SM3,                    # rb -> rm3
    "gor": SCF_TO_SM3 / STB_TO_SM3,              # scf/STB -> sm3/sm3
    "ogr": STB_TO_SM3 / MSCF_TO_SM3,             # STB/Mscf -> sm3/sm3 (vaporised oil Rv, condensate-gas ratio)
    "bo": 1.0,                                   # rb/STB == rm3/sm3
    "bg": STB_TO_SM3 / MSCF_TO_SM3,              # rb/Mscf -> rm3/sm3
    "compressibility": 1.0 / PSI_TO_BAR,         # 1/psi -> 1/bar
    "density": LBFT3_TO_KGM3,                    # lb/ft3 -> kg/m3
    "viscosity": 1.0,
    "perm": 1.0,
    "productivity_index": STB_TO_SM3 / PSI_TO_BAR,  # rb/d/psi -> rm3/d/bar
    "dimensionless": 1.0,
}

UNIT_LABELS = {
    "field": {
        "pressure": "psia", "length": "ft", "oil_rate": "STB/d", "water_rate": "STB/d",
        "liquid_rate": "STB/d", "gas_rate": "Mscf/d", "oil_volume": "STB",
        "water_volume": "STB", "gas_volume": "Mscf", "res_volume": "rb", "gor": "scf/STB",
        "ogr": "STB/Mscf", "bo": "rb/STB", "bg": "rb/Mscf", "compressibility": "1/psi", "density": "lb/ft3",
        "viscosity": "cP", "perm": "mD", "productivity_index": "rb/d/psi",
        "temperature": "degF", "dimensionless": "-",
    },
    "metric": {
        "pressure": "bar", "length": "m", "oil_rate": "Sm3/d", "water_rate": "Sm3/d",
        "liquid_rate": "Sm3/d", "gas_rate": "Sm3/d", "oil_volume": "Sm3",
        "water_volume": "Sm3", "gas_volume": "Sm3", "res_volume": "Rm3", "gor": "Sm3/Sm3",
        "ogr": "Sm3/Sm3", "bo": "Rm3/Sm3", "bg": "Rm3/Sm3", "compressibility": "1/bar", "density": "kg/m3",
        "viscosity": "cP", "perm": "mD", "productivity_index": "Rm3/d/bar",
        "temperature": "degC", "dimensionless": "-",
    },
}

# big volumes are easier to read in these units
BIG_UNITS = {
    "field": {"oil_volume": ("MMSTB", 1e-6), "gas_volume": ("Bscf", 1e-6), "water_volume": ("MMSTB", 1e-6)},
    "metric": {"oil_volume": ("MSm3", 1e-6), "gas_volume": ("GSm3", 1e-9), "water_volume": ("MSm3", 1e-6)},
}


class Units:
    """Converts between user units ('field' or 'metric') and internal units."""

    def __init__(self, system="field"):
        system = str(system).lower()
        if system not in ("field", "metric"):
            raise ValueError("units must be 'field' or 'metric', got %r" % system)
        self.system = system

    def factor(self, qty):
        if self.system == "metric":
            return 1.0
        return _FIELD[qty]

    def to_internal(self, value, qty):
        if value is None:
            return None
        if qty == "temperature":
            return value if self.system == "metric" else (value - 32.0) / 1.8
        return value * self.factor(qty)

    def from_internal(self, value, qty):
        if value is None:
            return None
        if qty == "temperature":
            return value if self.system == "metric" else value * 1.8 + 32.0
        return value / self.factor(qty)

    def label(self, qty):
        return UNIT_LABELS[self.system][qty]

    def big(self, value_internal, qty):
        """Convert an internal volume to a 'big' display unit. Returns (value, label)."""
        v = self.from_internal(value_internal, qty)
        lab, f = BIG_UNITS[self.system][qty]
        return v * f, lab
