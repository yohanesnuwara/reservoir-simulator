"""Static figures (matplotlib, PNG)."""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# ---- palette (validated categorical order; single-hue sequential maps)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e1"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
PHASE = {"water": BLUE, "gas": ORANGE, "oil": AQUA}
BAND = "#b7d3f6"        # blue step 150
BAND_PRIOR = "#e4e3df"
DARK_BLUE = "#184f95"

QTY_PHASE = {"oil_rate": "oil", "water_rate": "water", "gas_rate": "gas",
             "water_inj_rate": "water", "gas_inj_rate": "gas", "bhp": None}
QTY_LABEL = {"oil_rate": "Oil rate", "water_rate": "Water rate", "gas_rate": "Gas rate",
             "water_inj_rate": "Water injection", "gas_inj_rate": "Gas injection", "bhp": "BHP"}
QTY_UNIT = {"oil_rate": "oil_rate", "water_rate": "water_rate", "gas_rate": "gas_rate",
            "water_inj_rate": "water_rate", "gas_inj_rate": "gas_rate", "bhp": "pressure"}
SIM_KEY = {"oil_rate": "oil_rate", "water_rate": "water_rate", "gas_rate": "gas_rate",
           "water_inj_rate": "water_inj", "gas_inj_rate": "gas_inj", "bhp": "bhp"}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
        "lines.linewidth": 1.8, "figure.dpi": 110,
    })


style()


def _dates(start, t):
    return pd.to_datetime(start) + pd.to_timedelta(np.asarray(t, float), unit="D")


def _fmt_dates(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ===================================================================== data
def plot_pvt(model, path):
    u = model.units
    pvt = model.pvt
    p = np.linspace(pvt.oil_p[0], pvt.oil_p[-1] / 1.3, 200)
    rs_s = pvt.rs_sat(p)
    rsi, pb = model.init.rs_oil, model.init.pb_oil
    Bo = pvt.Bo(p, rsi) if rsi > 0 else pvt.Bo(p)
    rs_line = np.minimum(rs_s, rsi) if rsi > 0 else rs_s
    sat = rs_line >= rs_s - 1e-12
    _, muo = pvt.oil(p, rs_line, sat)
    bg, mug = pvt.gas(p)
    bw, muw = pvt.water(p)
    P = u.from_internal(p, "pressure")
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    panels = [
        (axs[0, 0], u.from_internal(rs_line, "gor"), "Solution GOR Rs", u.label("gor"), PHASE["oil"]),
        (axs[0, 1], Bo, "Oil FVF Bo", u.label("bo"), PHASE["oil"]),
        (axs[0, 2], muo, "Oil viscosity", "cP", PHASE["oil"]),
        (axs[1, 0], u.from_internal(1.0 / bg, "bg"), "Gas FVF Bg", u.label("bg"), PHASE["gas"]),
        (axs[1, 1], mug, "Gas viscosity", "cP", PHASE["gas"]),
        (axs[1, 2], 1.0 / bw, "Water FVF Bw", u.label("bo"), PHASE["water"]),
    ]
    for ax, y, title, unit, col in panels:
        ax.plot(P, y, color=col)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xlabel("Pressure (%s)" % u.label("pressure"))
        if title.startswith("Gas FVF"):
            ax.set_yscale("log")
        if pb > 0 and title.startswith(("Solution", "Oil")):
            ax.axvline(u.from_internal(pb, "pressure"), color=MUTED, lw=0.8, ls="--")
            ax.annotate("pb", (u.from_internal(pb, "pressure"), ax.get_ylim()[1]), color=INK2, fontsize=8,
                        ha="left", va="top", xytext=(3, -2), textcoords="offset points")
    fig.suptitle("Fluid properties (PVT) at the initial solution GOR", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def plot_relperm(rp, path):
    rp = getattr(rp, "base", rp)                 # with relperm regions: the section's own curves
    sw = np.linspace(0, 1, 301)
    sg = np.linspace(0, 1 - rp.swc, 301)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    ax.plot(sw, rp.krw(sw), color=PHASE["water"], label="krw")
    ax.plot(sw, rp.krow(sw), color=PHASE["oil"], label="krow")
    ax.set_title("Water-oil")
    ax.set_xlabel("Water saturation Sw")
    ax.set_ylabel("Relative permeability")
    ax.legend(loc="upper center")
    ax = axs[1]
    ax.plot(sg, rp.krg(sg), color=PHASE["gas"], label="krg")
    ax.plot(sg, rp.krog(sg), color=PHASE["oil"], label="krog")
    ax.set_title("Gas-oil (at connate water)")
    ax.set_xlabel("Gas saturation Sg")
    ax.legend(loc="upper center")
    for a in axs:
        a.set_ylim(0, 1.02)
        a.set_xlim(0, 1)
    fig.suptitle("Relative permeability (Corey; three-phase oil by Stone II)", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, path)


# =================================================================== static
def _layer(model, arr, k):
    g = model.grid
    return g.to_full(np.asarray(arr, float)).reshape(g.nz, g.ny, g.nx)[k]


def plot_grid(model, path):
    g, u = model.grid, model.units
    nz = g.nz
    so = 1.0 - model.init.sw - model.init.sg
    cols = [("Permeability kx (mD)", g.kx, "Blues", True),
            ("Porosity", g.poro, "Blues", False),
            ("Initial oil saturation", so, "Greens", False),
            ("Depth of cell centre (%s)" % u.label("length"), u.from_internal(g.depth, "length"), "Greys", False)]
    fig, axs = plt.subplots(nz, 4, figsize=(13, 2.9 * nz + 0.6), squeeze=False)
    ext = [0, u.from_internal(g.dx_axis.sum(), "length"), 0, u.from_internal(g.dy_axis.sum(), "length")]
    for c, (title, arr, cmap, log) in enumerate(cols):
        vmin, vmax = float(np.min(arr)), float(np.max(arr))
        for k in range(nz):
            ax = axs[k, c]
            data = _layer(model, arr, k)
            norm = LogNorm(max(vmin, 1e-3), max(vmax, vmin * 1.01 + 1e-3)) if log else None
            im = ax.imshow(data, origin="lower", cmap=cmap, extent=ext, norm=norm,
                           vmin=None if log else (0 if "saturation" in title else vmin),
                           vmax=None if log else (1 if "saturation" in title else vmax), aspect="auto")
            if c == 3:
                ax.contour(data, levels=6, colors=SURFACE, linewidths=0.6, origin="lower", extent=ext)
            ax.grid(False)
            for w in model.wells:
                if (k + 1) in w.layers:
                    x = (w.i - 0.5) / g.nx * ext[1]
                    y = (w.j - 0.5) / g.ny * ext[3]
                    ax.plot(x, y, "v" if w.is_producer else "^", ms=6, color=INK, mec=SURFACE, mew=1)
                    ax.annotate(w.name, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK)
            if k == 0:
                ax.set_title(title)
            ax.set_ylabel("Layer %d\ny (%s)" % (k + 1, u.label("length")) if c == 0 else "")
            if k == nz - 1:
                ax.set_xlabel("x (%s)" % u.label("length"))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Static model per layer (triangles: producers point down, injectors up)", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def plot_cross_section(model, path, maps=None, titles=None):
    """Oil / gas / water distribution in an x-z section through the middle row."""
    g, u = model.grid, model.units
    j = g.ny // 2
    states = maps or [{"sw": model.init.sw, "sg": model.init.sg}]
    titles = titles or ["Initial"]
    fig, axs = plt.subplots(len(states), 1, figsize=(11, 2.6 * len(states) + 0.5), squeeze=False)
    for a, (st, ttl) in enumerate(zip(states, titles)):
        ax = axs[a, 0]
        sw, sg = np.asarray(st["sw"], float), np.asarray(st["sg"], float)
        so = 1 - sw - sg
        for c in np.where(g.j == j)[0]:
            x0 = u.from_internal(np.sum(g.dx_axis[:g.i[c]]), "length")
            w_ = u.from_internal(g.dx[c], "length")
            z0 = u.from_internal(g.top[c], "length")
            h = u.from_internal(g.dz[c], "length")
            # stacked bar per cell: gas on top, oil, water at the bottom
            ax.add_patch(plt.Rectangle((x0, z0), w_, h * sg[c], color=PHASE["gas"], lw=0))
            ax.add_patch(plt.Rectangle((x0, z0 + h * sg[c]), w_, h * so[c], color=PHASE["oil"], lw=0))
            ax.add_patch(plt.Rectangle((x0, z0 + h * (sg[c] + so[c])), w_, h * sw[c], color=PHASE["water"], lw=0))
            ax.add_patch(plt.Rectangle((x0, z0), w_, h, fill=False, ec=SURFACE, lw=1.0))
        ax.set_xlim(0, u.from_internal(g.dx_axis.sum(), "length"))
        zt = u.from_internal(g.top[g.j == j].min(), "length")
        zb = u.from_internal((g.top + g.dz)[g.j == j].max(), "length")
        ax.set_ylim(zb, zt)
        ax.set_ylabel("Depth (%s)" % u.label("length"))
        ax.set_title("%s - row j = %d (bar height in each cell = saturation)" % (ttl, j + 1))
        ax.grid(False)
    axs[-1, 0].set_xlabel("x (%s)" % u.label("length"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=PHASE[k]) for k in ("gas", "oil", "water")]
    fig.legend(handles, ["Gas", "Oil", "Water"], loc="upper right", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


# ================================================================== history
def plot_match(hist, obs_quantities, model, path, runs=None, prior_runs=None, title="", wells=None):
    """Observed vs simulated per well.  runs: list of Results (ensemble) or a single Results."""
    u = model.units
    if runs is not None and not isinstance(runs, list):
        runs = [runs]
    runs = [r for r in (runs or []) if not isinstance(r, str)]
    prior_runs = [r for r in (prior_runs or []) if not isinstance(r, str)]
    qs = list(obs_quantities)
    names = {m.name for m in model.wells}
    wells = wells or [w for w in hist.wells if w in names
                      and any(np.any(np.isfinite(hist.data[(w, q)])) for q in qs)]
    fig, axs = plt.subplots(len(wells), len(qs), figsize=(3.4 * len(qs) + 0.5, 2.1 * len(wells) + 0.8),
                            squeeze=False, sharex=True)
    d_hist = _dates(hist.start, hist.t)
    for r_i, w in enumerate(wells):
        for c_i, q in enumerate(qs):
            ax = axs[r_i, c_i]
            sk = SIM_KEY[q]
            n = hist.n
            for r in prior_runs:
                ax.plot(d_hist, u.from_internal(r.wells[w][sk][:n], QTY_UNIT[q]), color=MUTED, lw=0.6, alpha=0.35)
            ens = len(runs) > 1
            for r in runs:
                ax.plot(d_hist, u.from_internal(r.wells[w][sk][:n], QTY_UNIT[q]),
                        color=BLUE, lw=0.8 if ens else 1.8, alpha=0.35 if ens else 1.0)
            y = hist.data[(w, q)]
            ax.plot(d_hist, u.from_internal(y, QTY_UNIT[q]), "o", ms=2.6, color=INK, alpha=0.75)
            if r_i == 0:
                ax.set_title("%s (%s)" % (QTY_LABEL[q], u.label(QTY_UNIT[q])))
            if c_i == 0:
                ax.set_ylabel(w, rotation=0, ha="right", va="center", color=INK, fontsize=9)
            ax.set_ylim(bottom=0)
            _fmt_dates(ax)
    handles = [plt.Line2D([], [], color=INK, marker="o", ls="", ms=4, label="Observed")]
    if prior_runs:
        handles.append(plt.Line2D([], [], color=MUTED, lw=1.5, label="Prior ensemble"))
    if runs:
        handles.append(plt.Line2D([], [], color=BLUE, lw=1.5,
                                  label="History-matched ensemble" if len(runs) > 1 else "Simulated"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles))
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.38 / fig.get_figheight()))
    _save(fig, path)


def _field_obs(hist, col):
    tot = np.zeros(hist.n)
    any_ = np.zeros(hist.n, bool)
    for w in hist.wells:
        v = hist.data[(w, col)]
        tot += np.where(np.isfinite(v), v, 0.0)
        any_ |= np.isfinite(v)
    return np.where(any_, tot, np.nan)


def plot_field_match(hist, model, path, runs=None, prior_runs=None, title=""):
    u = model.units
    if runs is not None and not isinstance(runs, list):
        runs = [runs]
    runs = [r for r in (runs or []) if not isinstance(r, str)]
    prior_runs = [r for r in (prior_runs or []) if not isinstance(r, str)]
    qs = [q for q in ("oil_rate", "water_rate", "gas_rate", "water_inj_rate")
          if np.any(np.isfinite(_field_obs(hist, q)) & (np.nan_to_num(_field_obs(hist, q)) > 0))]
    fig, axs = plt.subplots(1, len(qs), figsize=(3.6 * len(qs), 3.2), squeeze=False)
    d = _dates(hist.start, hist.t)
    n = hist.n
    for a, q in enumerate(qs):
        ax = axs[0, a]
        sk = SIM_KEY[q]
        for r in prior_runs:
            ax.plot(d, u.from_internal(r.field[sk][:n], QTY_UNIT[q]), color=MUTED, lw=0.6, alpha=0.35)
        for r in runs:
            ax.plot(d, u.from_internal(r.field[sk][:n], QTY_UNIT[q]), color=BLUE,
                    lw=0.8 if len(runs) > 1 else 1.8, alpha=0.35 if len(runs) > 1 else 1)
        ax.plot(d, u.from_internal(_field_obs(hist, q), QTY_UNIT[q]), "o", ms=2.6, color=INK, alpha=0.75)
        ax.set_title("Field %s (%s)" % (QTY_LABEL[q].lower(), u.label(QTY_UNIT[q])))
        ax.set_ylim(bottom=0)
        _fmt_dates(ax)
    handles = [plt.Line2D([], [], color=INK, marker="o", ls="", ms=4, label="Observed")]
    if prior_runs:
        handles.append(plt.Line2D([], [], color=MUTED, lw=1.5, label="Prior ensemble"))
    if runs:
        handles.append(plt.Line2D([], [], color=BLUE, lw=1.5,
                                  label="History-matched ensemble" if len(runs) > 1 else "Simulated"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles))
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.38 / fig.get_figheight()))
    _save(fig, path)


# ================================================================= forecast
def plot_fan(fs_post, fs_prior, hist, model, fluid, path, start, truth=None):
    u = model.units
    t = fs_post["t"]
    d = _dates(start, t)
    rate_key, cum_key = ("oil_rate", "cum_oil") if fluid == "oil" else ("gas_rate", "cum_gas")
    rate_u, vol_u = ("oil_rate", "oil_volume") if fluid == "oil" else ("gas_rate", "gas_volume")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, conv, lab in ((axs[0], rate_key, lambda v: u.from_internal(v, rate_u), u.label(rate_u)),
                               (axs[1], cum_key, lambda v: u.big(v, vol_u)[0], u.big(1.0, vol_u)[1])):
        if fs_prior is not None:
            s = fs_prior["stats"][key]
            ax.fill_between(d, conv(s["P90"]), conv(s["P10"]), color=BAND_PRIOR, lw=0, label="Prior P90-P10")
        s = fs_post["stats"][key]
        ax.fill_between(d, conv(s["P90"]), conv(s["P10"]), color=BAND, lw=0, label="P90-P10")
        ax.plot(d, conv(s["P90"]), color=DARK_BLUE, lw=1.0, ls="--", label="P90 (low)")
        ax.plot(d, conv(s["P10"]), color=DARK_BLUE, lw=1.0, ls=":", label="P10 (high)")
        ax.plot(d, conv(s["P50"]), color=BLUE, lw=2.0, label="P50")
        if truth is not None:
            ax.plot(_dates(start, truth.t), conv(truth.field[key]), color=ORANGE, lw=1.6, label="Truth (synthetic)")
        if hist is not None:
            if key == rate_key:
                obs = _field_obs(hist, rate_key)
            else:
                obs = np.nancumsum(_field_obs(hist, rate_key) * np.diff(np.concatenate([[0.0], hist.t])))
            ax.plot(_dates(start, hist.t), conv(obs), "o", ms=2.4, color=INK, alpha=0.7, label="Observed")
            ax.axvline(_dates(start, [hist.t[-1]])[0], color=INK2, lw=0.8)
            ax.annotate("end of history", (_dates(start, [hist.t[-1]])[0], 1.0), xycoords=("data", "axes fraction"),
                        xytext=(4, -4), textcoords="offset points", fontsize=8, color=INK2, va="top")
        ax.set_ylim(bottom=0)
        ax.set_ylabel(lab)
        _fmt_dates(ax)
    axs[0].set_title("Field %s rate" % fluid)
    axs[1].set_title("Field cumulative %s" % fluid)
    axs[1].legend(loc="upper left")
    fig.suptitle("Probabilistic forecast. P-values per time step; P90 = 90% chance of exceeding (low case)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, path)


def plot_eur(fs_post, fs_prior, model, fluid, path, truth_eur=None):
    u = model.units
    vol_u = "oil_volume" if fluid == "oil" else "gas_volume"
    lab = u.big(1.0, vol_u)[1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    def exceed(v):
        x = np.sort(u.big(np.asarray(v), vol_u)[0])
        pr = 1.0 - (np.arange(x.size) + 0.5) / x.size
        return x, pr

    if fs_prior is not None:
        x, pr = exceed(fs_prior["eur"])
        ax.step(x, pr * 100, where="mid", color=MUTED, lw=1.5, label="Prior (not history-matched)")
    x, pr = exceed(fs_post["eur"])
    ax.step(x, pr * 100, where="mid", color=BLUE, lw=2.0, label="History-matched")
    for k, y in (("P90", 90.0), ("P50", 50.0), ("P10", 10.0)):
        v = u.big(fs_post["summary"]["EUR"][k], vol_u)[0]
        ax.plot([v], [y], "o", ms=7, color=BLUE, mec=SURFACE, mew=2, zorder=5)
        ax.annotate("%s = %.3g %s" % (k, v, lab), (v, y), xytext=(10, 0), textcoords="offset points",
                    fontsize=8.5, color=INK, va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9))
    if truth_eur is not None:
        v = u.big(truth_eur, vol_u)[0]
        ax.axvline(v, color=ORANGE, lw=2, label="Truth (synthetic)")
    ax.set_xlabel("EUR %s (%s)" % (fluid, lab))
    ax.set_ylabel("Probability of exceeding (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left")
    ax.set_title("EUR distribution (expectation curve)")
    fig.tight_layout()
    _save(fig, path)


def plot_parameters(hm, path):
    params = hm["params"]
    n = len(params)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.5 * nrow + 0.5), squeeze=False)
    for i, p in enumerate(params):
        ax = axs[i // ncol, i % ncol]
        pri = hm["prior_X"][i]
        post = hm["post_X"][i]
        logx = p.dist == "loguniform"
        lo, hi = (p.lo, p.hi) if np.isfinite(p.lo) and np.isfinite(p.hi) else (min(pri.min(), post.min()), max(pri.max(), post.max()))
        bins = np.geomspace(lo, hi, 16) if logx else np.linspace(lo, hi, 16)
        ax.hist(pri, bins=bins, color=BAND_PRIOR, ec=SURFACE, lw=1, label="Prior")
        ax.hist(post, bins=bins, color=BLUE, alpha=0.85, ec=SURFACE, lw=1, label="Posterior")
        if p.truth is not None:
            ax.axvline(float(p.truth), color=ORANGE, lw=2, label="Truth (synthetic)")
        if logx:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(p.name, fontsize=9)
        ax.set_yticks([])
        ax.grid(False)
    for j in range(n, nrow * ncol):
        axs[j // ncol, j % ncol].axis("off")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3)
    fig.suptitle("Uncertain parameters: prior vs history-matched", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.38 / fig.get_figheight()))
    _save(fig, path)


def plot_misfit(hm, path):
    its = hm["iterations"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    data = [it["misfit"] for it in its]
    labels = ["Prior"] + ["After %d" % k for k in range(1, len(its))]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
    for b in bp["boxes"]:
        b.set_facecolor(BAND)
        b.set_edgecolor(BLUE)
    for m in bp["medians"]:
        m.set_color(DARK_BLUE)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_yscale("log")
    ax.axhline(1.0, color=INK2, lw=0.8, ls="--")
    ax.annotate("misfit = 1: matched within measurement error", (0.5, 1.0), xytext=(2, 3), textcoords="offset points",
                fontsize=8, color=INK2)
    ax.set_ylabel("Normalised misfit")
    ax.set_title("History-match quality by ES-MDA iteration")
    fig.tight_layout()
    _save(fig, path)


def plot_drive(drive, start, path, t_hist_end=None):
    t = drive["t"]
    d = _dates(start, t)
    names = list(drive["indices"])
    Y = np.vstack([np.nan_to_num(drive["indices"][k]) for k in names])
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax = axs[0]
    ax.stackplot(d, Y, colors=CATEGORICAL[:len(names)], labels=names, edgecolor=SURFACE, linewidth=1.0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of drive energy")
    ax.set_title("Drive mechanism indices (material balance on the simulated field average)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax = axs[1]
    ax.plot(d, drive["closure"] * 100, color=INK2, lw=1.2)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel("MB closure (%)")
    ax.set_title("Tank material-balance closure (non-zero = pressure gradients not captured by a tank)", fontsize=9)
    for a in axs:
        if t_hist_end is not None:
            a.axvline(_dates(start, [t_hist_end])[0], color=INK2, lw=0.8)
        _fmt_dates(a)
    fig.tight_layout()
    _save(fig, path)


def plot_pressure(runs_post, model, start, path, hist=None, title="Average reservoir pressure"):
    u = model.units
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ok = [r for r in runs_post if not isinstance(r, str)]
    if len(ok) > 1:
        M = np.vstack([r.field["pressure"] for r in ok])
        d = _dates(start, ok[0].t)
        ax.fill_between(d, u.from_internal(np.percentile(M, 10, 0), "pressure"),
                        u.from_internal(np.percentile(M, 90, 0), "pressure"), color=BAND, lw=0, label="P90-P10 band")
        ax.plot(d, u.from_internal(np.percentile(M, 50, 0), "pressure"), color=BLUE, label="P50")
    else:
        r = ok[0]
        ax.plot(_dates(start, r.t), u.from_internal(r.field["pressure"], "pressure"), color=BLUE, label="Simulated")
    if hist is not None:
        ax.axvline(_dates(start, [hist.t[-1]])[0], color=INK2, lw=0.8)
    ax.set_ylabel("Pressure (%s)" % u.label("pressure"))
    ax.set_title(title)
    ax.legend(loc="upper right")
    _fmt_dates(ax)
    fig.tight_layout()
    _save(fig, path)
