"""Saturation functions (SCAL): Corey relative permeability, Stone II three-phase
oil relative permeability, and simple power-law capillary pressure."""
import numpy as np

from . import ad


class RelPerm:
    """Corey-type relative permeabilities.

    Two-phase curves
        krw(Sw)  = krw_max * Swn^nw,           Swn = (Sw - Swcr) / (1 - Swcr - Sorw)
                   Swcr: the critical water saturation (like ECLIPSE SWCR), where water starts to flow;
                   default Swc (the connate water, the end point of the other curves and of Pcow)
        krow(Sw) = kro_max * Son^now,          Son = (1 - Sw - Sorw) / (1 - Swc - Sorw)
        krg(Sg)  = krg_max * Sgn^ng,           Sgn = (Sg - Sgc) / (1 - Swc - Sgc - Sorg)
        krog(Sg) = kro_max * Sogn^nog,         Sogn = (1 - Sg - Swc - Sorg) / (1 - Swc - Sgc - Sorg)
    Three-phase oil: Stone's model II (normalised by kro_max).
    Capillary pressure (internal pressure units, bar)
        Pcow(Sw) = pcow_max * (1 - (Sw - Swc)/(1 - Swc))^pcow_exp
                   (pcow_max per cell when initial.swatinit scales it, like ECLIPSE SWATINIT)
        Pcog(Sg) = pcog_max * (Sg / (1 - Swc))^pcog_exp
    """

    def __init__(self, swc=0.2, sorw=0.25, sorg=0.1, sgc=0.05,
                 krw_max=0.4, kro_max=1.0, krg_max=0.8,
                 nw=2.0, now=2.0, ng=2.0, nog=2.0,
                 pcow_max=0.0, pcow_exp=3.0, pcog_max=0.0, pcog_exp=2.0, swcr=None):
        self.swc, self.sorw, self.sorg, self.sgc = swc, sorw, sorg, sgc
        self.swcr = swc if swcr is None else swcr
        if not (np.all(0.0 <= np.asarray(self.swcr)) and np.all(np.asarray(self.swcr) + sorw < 1.0)):
            raise ValueError("Inconsistent end points: need 0 <= Swcr and Swcr + Sorw < 1 (Swcr %g)" % self.swcr)
        self.krw_max, self.kro_max, self.krg_max = krw_max, kro_max, krg_max
        self.nw, self.now, self.ng, self.nog = nw, now, ng, nog
        self.pcow_max, self.pcow_exp = pcow_max, pcow_exp
        self.pcog_max, self.pcog_exp = pcog_max, pcog_exp
        for nm in ("nw", "now", "ng", "nog"):
            if np.any(np.asarray(getattr(self, nm)) < 1.0):
                raise ValueError("Corey exponent %s must be >= 1 (got %g)" % (nm, getattr(self, nm)))
        if swc + sorw >= 1.0 or swc + sorg + sgc >= 1.0:
            raise ValueError("Inconsistent end points: Swc + Sorw (and Swc + Sorg + Sgc) must be < 1")

    # ---------------------------------------------------------- two-phase
    def krw(self, sw):
        swn = ad.clip((sw - self.swcr) / (1.0 - self.swcr - self.sorw), 0.0, 1.0)
        return self.krw_max * swn ** self.nw

    def krow(self, sw):
        son = ad.clip((1.0 - sw - self.sorw) / (1.0 - self.swc - self.sorw), 0.0, 1.0)
        return self.kro_max * son ** self.now

    def krg(self, sg):
        sgn = ad.clip((sg - self.sgc) / (1.0 - self.swc - self.sgc - self.sorg), 0.0, 1.0)
        return self.krg_max * sgn ** self.ng

    def krog(self, sg):
        son = ad.clip((1.0 - sg - self.swc - self.sorg) / (1.0 - self.swc - self.sgc - self.sorg), 0.0, 1.0)
        return self.kro_max * son ** self.nog

    # -------------------------------------------------------- three-phase
    def evaluate(self, sw, sg):
        """Return krw, kro, krg for arrays or AD saturations."""
        krw = self.krw(sw)
        krg = self.krg(sg)
        krow = self.krow(sw)
        krog = self.krog(sg)
        k = self.kro_max
        kro = k * ((krow / k + krw) * (krog / k + krg) - (krw + krg))
        kro = ad.where(ad.value(kro) < 0.0, 0.0, kro)
        return krw, kro, krg

    # ------------------------------------------------- capillary pressure
    def pcow(self, sw):
        """pcow_max may be one value or one per cell (SWATINIT scaling, set by equil.equilibrate)."""
        if np.ndim(self.pcow_max) == 0 and self.pcow_max == 0.0:
            return 0.0 * sw
        swn = ad.clip((sw - self.swc) / (1.0 - self.swc), 0.0, 1.0)
        return self.pcow_max * (1.0 - swn) ** self.pcow_exp

    def pcog(self, sg):
        if self.pcog_max == 0.0:
            return 0.0 * sg
        sgn = ad.clip(sg / (1.0 - self.swc), 0.0, 1.0)
        return self.pcog_max * sgn ** self.pcog_exp

    def sw_from_pcow(self, pc):
        """Invert Pcow for initialisation (numpy only)."""
        pc = np.asarray(pc, float)
        pmax = np.asarray(self.pcow_max, float)
        if pmax.ndim == 0 and pmax == 0.0:
            return np.where(pc > 0.0, self.swc, 1.0)
        if pmax.ndim == 1 and pc.ndim == 2:               # per-cell scaling, sub-samples along axis 1
            pmax = pmax[:, None]
        x = np.where(pmax > 0.0, np.clip(pc / np.maximum(pmax, 1e-30), 0.0, 1.0), np.where(pc > 0.0, 1.0, 0.0))
        swn = 1.0 - x ** (1.0 / self.pcow_exp)
        return self.swc + swn * (1.0 - self.swc)

    def sg_from_pcog(self, pc, sw):
        pc = np.asarray(pc, float)
        if self.pcog_max == 0.0:
            return np.where(pc > 0.0, 1.0 - sw, 0.0)
        x = np.clip(pc / self.pcog_max, 0.0, 1.0)
        sg = x ** (1.0 / self.pcog_exp) * (1.0 - self.swc)
        return np.minimum(sg, 1.0 - sw)


# the water curve's parameters a relperm region may set (Swc, Sorw and the rest stay field-wide: they are the end
# points of the other curves, of Pcow and of the initialisation)
REGION_KEYS = ("krw_max", "nw", "swcr")


def build_relperm(cfg, units, grid=None):
    """relperm section -> RelPerm. With `regions` (like SATNUM for the water curve; needs the grid):
        relperm:
          swc: 0.35, krw_max: 0.3, nw: 3, ...           region 0: cells in no box
          regions:
            - {name: south, i: [1, 19], krw_max: 0.8, nw: 4, swcr: 0.3}
    a box per region (1-based inclusive i / j / k ranges; a later box overrides an earlier one) that overrides any
    of krw_max, nw, swcr for its cells. The curve parameters become one value per cell; `rp.base` keeps the
    section's own curves (for plots)."""
    c = dict(cfg)
    regions = c.pop("regions", None) or []
    if regions:
        if grid is None:
            raise ValueError("relperm.regions needs the grid")
        from .pvt import pvt_region_index
        base = build_relperm(c, units)
        for r in regions:
            bad = [k for k in r if k not in ("name", "i", "j", "k") + REGION_KEYS]
            if bad:
                raise ValueError("relperm.regions %r: only %s per region (got %s)" % (
                    r.get("name"), ", ".join(REGION_KEYS), ", ".join(bad)))
        idx = pvt_region_index(regions, grid)
        for key in REGION_KEYS:
            vals = np.array([float(getattr(base, key))] + [float(r.get(key, getattr(base, key))) for r in regions])
            c[key] = vals[idx]
        kw = {k: (c[k] if k in REGION_KEYS else float(c[k])) for k in
              ("swc", "swcr", "sorw", "sorg", "sgc", "krw_max", "kro_max", "krg_max",
               "nw", "now", "ng", "nog", "pcow_exp", "pcog_exp") if k in c}
        if "pcow_max" in c:
            kw["pcow_max"] = units.to_internal(float(c["pcow_max"]), "pressure_diff")
        if "pcog_max" in c:
            kw["pcog_max"] = units.to_internal(float(c["pcog_max"]), "pressure_diff")
        rp = RelPerm(**kw)
        rp.base = base
        rp.region = idx
        rp.region_names = ["rest"] + [str(r.get("name", "region%d" % (n + 1))) for n, r in enumerate(regions)]
        return rp
    kw = {k: float(c[k]) for k in ("swc", "swcr", "sorw", "sorg", "sgc", "krw_max", "kro_max", "krg_max",
                                   "nw", "now", "ng", "nog", "pcow_exp", "pcog_exp") if k in c}
    if "pcow_max" in c:
        kw["pcow_max"] = units.to_internal(float(c["pcow_max"]), "pressure_diff")
    if "pcog_max" in c:
        kw["pcog_max"] = units.to_internal(float(c["pcog_max"]), "pressure_diff")
    return RelPerm(**kw)
