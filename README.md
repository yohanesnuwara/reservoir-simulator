# resim: a simple black-oil reservoir simulator with history matching and P90/P50/P10 forecasts

> **Sandbox-level reservoir simulator: not tested against a benchmark.**
> The environment is managed with [uv](https://docs.astral.sh/uv/): run `uv sync` once, then prefix commands with `uv run`.

`resim` is a small reservoir-engineering toolkit written from scratch in Python.
It contains **no code from OPM Flow or any other GPL project**: the simulator,
PVT correlations, well model, aquifer model and history-matching algorithm are
all implemented here. Its only dependencies are numpy, scipy, pandas, matplotlib
and PyYAML, all under permissive (BSD/MIT-style) licenses. The code itself is
MIT-licensed (see `LICENSE`).

It runs the complete workflow from a single YAML file and a production CSV:

```
 1. Rock & fluid data ──► 2. Static model ──► 3. Dynamic model ──► 4. Base case ──► 5. History match ──► 6. Forecast + uncertainty
   φ, k, cr, PVT,          grid, structure,     initial p & S,       one run vs        ES-MDA ensemble      P90 / P50 / P10
   SCAL (kr, Pc),          properties,          wells, aquifer,      history           conditioned to       profiles and EUR
   contacts, pi            volumetrics          drive mechanisms                       production data
        ▲                                                                                     │
        └──────────── if no reasonable parameter set matches: revisit data / static model ◄───┘
```

The model must exist (step 3) **before** it can be history matched (step 5).
History matching means calibrating the uncertain inputs of that model until it
reproduces the observed production.

---

## Quick start

```bash
uv sync                                  # creates .venv with numpy, scipy, pandas, matplotlib, pyyaml (+ pytest)

# full workflow on the oil example (about 7 min on 2 cores, faster with more cores; --quick for a 2-min try)
uv run python run.py workflow examples/oil_reservoir/config.yaml

# only the deterministic base case (steps 1-4), about 15 s
uv run python run.py simulate examples/oil_reservoir/config.yaml

# gas example (metric units, uses BHP data in the match; about 5 min on 2 cores)
uv run python run.py workflow examples/gas_reservoir/config.yaml

# verification tests against analytical solutions
uv run pytest tests
```

Tools for working on a field model case by case:

```bash
# a history-match round as a small overlay on a base config (only what the round changes, and why)
uv run python run.py make-case model/hm2/overlay.yaml --base model/base/config.yaml      # writes model/hm2/config.yaml

# one run over the history, kept for a results page: maps.npz (pressure and saturations per report step),
# wells.csv (simulated beside history), summary.json (misfit per well and quantity)
uv run python run.py run model/hm2/best.yaml [--set aquifer.productivity_index=50 ...] [--out DIR]

# read a history-match round: misfit by stage, bias or trend per well and quantity, parameters on their bounds
uv run python run.py diagnose model/hm2/config.yaml [--text]

# blind test: a case matched on the history to a cut date, its posterior run over the full history and scored
# on the months after the cut, with one error model for every case compared
uv run python run.py blind model/hm2_blind/config.yaml --full-history history/production.csv --cut 2026-01-01 \
    [--errors-from model/hm2/config.yaml] [--monthly WELL --from 2026-05] [--summary model/blind.json]

# do the black-oil tables (with Rv) reproduce the equation of state? one cell depleted against the EOS CVD
uv run python run.py cvd-check pvt/my_fluid      # pvto.csv, pvtg.csv, cvd.csv, summary.json as black_oil_tables writes them

# wellhead flowing pressure (resim has no tubing): a tubing relation fitted per well to measured days
# (p_bh^2 = a p_wh^2 + b q_g^2 [+ c LGR p_bh]), applied to a run's bottomhole pressure and rates
uv run python run.py wellhead history/daily.csv results/4_base_case/well_inflow.json   # -> well_inflow_wellhead.json,
#    wellhead_fit.json, wellhead.png (WHFP against cumulative gas per well, measured days overlaid)
```

Results go to `<config folder>/results/` (change with `--out`). Open
`results/report.md`; every figure and CSV is in the numbered sub-folders.
`--workers N` sets the number of parallel simulations (default: all CPU cores).

To use your own field: copy `examples/oil_reservoir/config.yaml`, replace the
numbers (every entry is commented), put your production data in the CSV format
below, delete the `truth:` entries, and run `workflow`.

---

## What the simulator solves

**Fully implicit three-phase black-oil model** on a Cartesian grid. Layers have one thickness each (layer cake), or
split a gross-thickness map in fixed proportions (`grid.thickness`: a scalar, an ny x nx list or `{file}`; `dz` then
gives the layer proportions):

* Phases: water, oil, gas. Components: water, stock-tank oil, surface gas.
  Gas dissolves in oil (Rs). With a gas table that has Rv, oil also vaporises in
  the gas (gas condensate, volatile oil); without one the gas is dry (Rv = 0).
* Unknowns per cell: oil pressure *p*, *Sw*, and *Sg*, *Rs* or *Rv* (variable
  switching when free gas or oil appears or disappears: the bubble point and the
  dew point are tracked per cell).
* Mass conservation per cell for each component, two-point flux
  approximation, upstream mobility weighting, gravity, capillary pressure, and
  pressure-dependent pore volume (rock compressibility).
* Newton-Raphson on the full system. The Jacobian is exact, built by
  forward-mode automatic differentiation (`resim/ad.py`). Sparse direct linear
  solver, adaptive time steps with automatic cuts.
* **Wells**: Peaceman well index, multi-layer completions, wellbore hydrostatic
  head. A vertical well is a column (`i`, `j`, `perforations`); a deviated or
  horizontal well is a list of completed cells (`completions: [[i, j, k, dir, length], ...]`,
  dir x, y or z, length the open length in the cell, default the whole cell), its
  index taken across the well's direction; automatic switching between rate control (oil, water, gas or liquid rate)
  and BHP limits. Injectors inject water or gas.
* **Aquifer**: Fetkovich analytical aquifer (strength = productivity index, size =
  pore volume) on any grid boundary.
* **Initialisation**: hydrostatic equilibrium from a datum pressure and the
  OWC/GOC, optional capillary transition zones, gas cap with saturated oil at the GOC.

### Drive mechanisms you can represent

| Drive | How |
|---|---|
| Solution-gas (depletion) drive | default: oil with `pb`/`rsi`; gas evolves when *p < pb* |
| Gas-cap drive | set `initial.goc` above the OWC |
| Water drive | `aquifer:` section (Fetkovich; strength and size are typical history-match parameters) |
| Waterflood / gas injection | injector wells |
| Compaction drive | `rock.compressibility` |
| Dry-gas reservoir | `goc = owc` (gas-water contact), `reservoir_fluid: gas` |
| Gas condensate (condensate banking, revaporisation) | as dry gas, with a gas table that has Rv (below); `initial.rv` for a gas above its dew point |

After every run the tool computes **drive indices** with a Havlena–Odeh
material balance on the simulated field-average pressure. They show the fraction
of the energy that came from depletion, gas cap, aquifer, compaction and
injection (`4_base_case/drive_indices.png`).

### PVT

* `pvt.source: correlations` builds black-oil tables from API, gas gravity,
  temperature and bubble point (Standing, Beggs–Robinson, Vasquez–Beggs, Sutton,
  Dranchuk–Abou-Kassem Z-factor, Lee–Gonzalez–Eakin, McCain). If you know both
  `pb` and `rsi` from a PVT report, the Rs curve is calibrated to them.
* `pvt.source: tables` uses your lab data (see `examples/pvt_tables/`).
* **Vaporised oil.** A `gas_table` with Rv makes the gas carry oil:
  * `p, rv_sat, bg_sat, mug_sat, bg_dry, mug_dry` (ECLIPSE PVTG: at each pressure
    the saturated gas and the dry gas; an `rv_dry` column, if there, must be 0), or
  * `p, bg, mug, rv` (Rv of the saturated gas; the dry gas is taken as the same).

  Bg and mu_g are linear in Rv between the dry and the saturated gas. Rv is in
  Sm3/Sm3 (metric) or STB/Mscf (field). The oil table is then the condensate's
  (the liquid phase of a CVD). By default the initial gas is saturated at its
  pressure; `initial.rv` gives a leaner gas, undersaturated until the pressure
  falls to its own dew point. `pvt.vaporized_oil: false` ignores a table's Rv.
  Produced oil includes the gas's condensate; `oip_vap` in the field results is
  the oil carried by the gas in place.

### Verification (`tests/`)

| Test | Result |
|---|---|
| AD Jacobian vs finite differences (all terms: wells, aquifer, Pc, both hydrocarbon states) | max relative error < 1e-5 |
| The same with vaporised oil: saturated, undersaturated oil and undersaturated gas cells | max relative error < 1e-5 |
| Gas condensate tank with immobile condensate (a CVD): producing CGR = Rv_sat(p), mass balance | CGR to 1e-6, oil balance < 1e-5 |
| Lean gas above its dew point: constant CGR and no condensate until its own dew point, then saturated | switch at the dew point |
| 1-D waterflood vs Buckley–Leverett analytical solution | mean saturation error 0.014 |
| Closed tank, undersaturated oil vs exact material balance | pressure within 0.1 % |
| Gas reservoir p/z straight line vs model GIIP | GIIP within 1 % |
| ES-MDA on a linear-Gaussian problem vs exact Bayesian posterior | mean and covariance match |
| Gas cap + aquifer + water and gas injection: mass conservation | oil and gas balance < 1e-5, tank MB within 5 % |
| Rate-controlled producer that cannot deliver switches to its BHP limit | BHP held at the limit |
| Thickness map: proportional layers, cell tops per column; a scalar thickness equals the layer cake | exact |
| Horizontal completion: well index = the vertical formula turned on its side, proportional to open length | exact |

The drive-index plot is also a check: a Havlena–Odeh tank material balance on
the simulated average pressure closes within a few per cent of what the
simulator produced.

---

## Your data

### Production history (CSV)

Long format, one row per well per period:

```
date,well,oil_rate,water_rate,gas_rate,water_inj_rate,gas_inj_rate,bhp
2018-01-31,P1,2600.1,0.0,1666.8,,,
2018-01-31,I1,,,,3500,,
```

* `date` is the **end** of the period, and rates are **average daily rates** over the
  period (monthly data from a production database fits directly).
* Include only the columns you have. Empty cells mean "not measured". A well with
  no row in a period is treated as shut.
* Units follow `units:` in the config (field: STB/d, Mscf/d, psia; metric: Sm3/d, bar).

### Is production data alone enough to history match?

**Yes, and that is the default set-up.** During the history the producers are
driven by the observed **liquid rate** (`history.control: lrat`). The match then
works on how the oil/water split (water cut) and the GOR develop, which carries
information about aquifer strength, relative permeability, permeability and
connectivity. Gas wells use `control: grat` and match water production.

What to be aware of:

* Without any pressure data, several parameter combinations can match equally
  well (non-uniqueness). That is the reason the tool uses an **ensemble** method
  and reports a range instead of a single "matched model".
* Any pressure data helps a lot, even a few static pressures, an RFT, or flowing
  BHPs. Add a `bhp` column and put `bhp` in `history.match`
  (the gas example does this).
* `history.bhp_min` matters: if a well cannot deliver the observed liquid rate in the
  model, it switches to BHP control and under-produces, which the match then
  penalises.
* Other control options: `orat` (follow oil, match water and gas), `bhp` (follow
  measured BHP, match rates), and per-well overrides with `history.well_controls`.

### No production history yet?

Remove `history.file`. The workflow then skips the history match, samples the
prior ranges (Monte Carlo) and gives P90/P50/P10 forecasts from those alone.
Give explicit forecast targets (numbers instead of `last`), e.g.
`producer_control: {mode: orat, target: 2000, bhp_min: 1200}`.

### History-match parameters

Any number in the config can be made uncertain by giving its `path` and a prior
range:

```yaml
history_match:
  ensemble_size: 40
  iterations: 4
  parameters:
    - {name: Perm multiplier, path: grid.perm_multiplier,      prior: loguniform, min: 0.4, max: 2.5}
    - {name: Aquifer PI,      path: aquifer.productivity_index, prior: loguniform, min: 2,   max: 80}
    - {name: Corey nw,        path: relperm.nw,                prior: uniform,    min: 1.5, max: 4}
    - {name: Skin P1,         path: wells.P1.skin,             prior: uniform,    min: -2,  max: 10}
    - {name: Layer 2 perm,    path: grid.permx.1,              prior: loguniform, min: 20,  max: 200}
```

Good candidates when only production data is available: permeability multiplier,
kv/kh, aquifer strength and size, relative-permeability end points and exponents,
OWC depth, and pore-volume multiplier. Keep the list short (5-12) and the ranges
realistic.

---

## How the history match and P90/P50/P10 work

**ES-MDA** (Ensemble Smoother with Multiple Data Assimilation, Emerick & Reynolds 2013):

1. Draw `ensemble_size` parameter sets from the prior ranges, giving that many models.
2. Simulate all of them over the history (in parallel).
3. Update all parameters together using the correlation between parameters and
   simulated data, pulling the simulated production towards the observations
   (with inflated errors, Σ 1/α = 1).
4. Repeat steps 2-3 `iterations` times. The final ensemble is a set of models that
   are all consistent with the history.
5. Run each matched model through the forecast. The spread of the outcomes gives
   the uncertainty.

**Convention (SPE-PRMS):** **P90 = low estimate** (90 % probability the actual
volume is at least this), **P50 = best**, **P10 = high**.
The P-curves in `forecast_fan.png` are percentiles **per time step**, so the P50
rate curve is not one single model. `members_eur.csv` lists every member's EUR
and parameters if you need representative P90/P50/P10 models.

The report also shows the **prior** (un-matched) range so you can see how much
the production history narrowed the uncertainty.

### Avoiding over-confident P90-P10 ranges

Treating hundreds of monthly rates as independent measurements makes any
ensemble method collapse to a range that is too narrow. Real errors are
correlated in time, and no model is perfect. Two settings counter this:

```yaml
history:
  errors:
    oil_rate: {rel: 0.05, abs: 10}   # measurement error: sigma = max(rel*value, abs)
    inflation: 2.5                   # multiply all sigmas (≈ sqrt of the error correlation length in periods)
  thin: 1                            # use every n-th period only
```

The synthetic examples let you check this: they are generated from a known
"truth", and the report states whether the true EUR falls inside the P90-P10
range. What we found while building the oil example:

| Oil example, 40 members | P90 / P50 / P10 EUR (MMSTB) | true EUR 20.5 |
|---|---|---|
| prior, no history match | 15.7 / 18.8 / 23.4 | inside, but the range is wide |
| matched, `inflation: 1.0` | 19.8 / 20.0 / 20.2 | **outside**: over-confident |
| matched, `inflation: 2.5` | 19.8 / 20.2 / 20.6 | inside |

With `inflation: 2.5`, 8 of the 9 true parameter values also fall inside their
posterior P90-P10 interval, which is about right for an 80 % interval.

### Ensemble size

Use **40 members for screening and 100 or more for numbers you report**.
In the gas example, GIIP and aquifer strength trade off against each other: a
smaller GIIP with a stronger aquifer reproduces the pressure decline as well as a
larger GIIP with a weaker aquifer. With 40 members that trade-off was
under-sampled and the true EUR landed just below P90. With 100 members it was
inside the range. Runtime grows linearly with ensemble size and divides by the
number of CPU cores (`--workers`).

If the true model fits the data about as well as the matched ensemble, but the
forecast still disagrees, the data cannot tell the alternatives apart. Then the
fix is more data (pressures!) or a larger ensemble, not a tighter match.

---

## Outputs

| Folder | Contents |
|---|---|
| `1_data` | PVT curves and table, relative permeability |
| `2_static` | property maps per layer, volumetrics (STOIIP, GIIP, pore volumes) |
| `3_dynamic` | initial fluid distribution (cross-section) |
| `4_base_case` | base case vs history (field and per well), pressure, drive indices, saturation sections, full results CSV; `well_inflow.json` for engineering_toolbox (below) |
| `5_history_match` | prior vs matched ensemble (field and wells), parameter histograms, misfit per iteration, ensembles as CSV |
| `6_forecast` | fan charts, EUR expectation curve, `forecast_percentiles.csv`, `eur_summary.csv`, `members_eur.csv` |
| `report.md` | summary of all six steps |

---

## Using the results in engineering_toolbox (production profile, pipe network)

Every base case writes `4_base_case/well_inflow.json` (`resim/export.py`): one row per producer per report step, in
the toolbox's `table:1.0` format with a unit per column. Besides the step-average rates it holds each well's inflow
at the end of the step as one linear relation, `q_res = J (p_wb - bhp)`:

* `productivity_index` J: sum over the perforations of WI x total mobility (reservoir m3/d per bar);
* `well_block_pressure` p_wb: the perforation cell pressures referred to the well's reference depth, weighted by
  WI x total mobility (also in `well_results.csv`);
* `reservoir_rate` and the `flowing_*` standard rates at that moment.

The toolbox side, `engineering_toolbox/process/interfaces/simulation3d/well_inflow.py`, turns it into:

1. a `production_profile:2.0` (yearly calendar-day rates per well) with a **composition** per well and year, made by
   recombining the reservoir fluid's separator gas and oil (the toolbox's EOS fluid and GOR flash model) at the
   simulated gas-oil ratio, plus water;
2. the **pipe network's inflow**: a field file's wells, templates and pipes are solved against the plant inlet
   pressure with this inflow in place of the tank model, giving per well and year the network's open-flow rates,
   bottomhole and wellhead pressures beside the simulated rates.

```bash
uv run python run.py simulate examples/oil_reservoir/config.yaml      # writes results_base_case/4_base_case/well_inflow.json
cd ../../../..                                                 # the repository root; Python 3.12+, no numpy needed
python3 -m engineering_toolbox.process.interfaces.simulation3d.well_inflow \
    engineering_toolbox/process/reservoir/simulation3d/examples/oil_reservoir/results_base_case/4_base_case/well_inflow.json \
    --project engineering_toolbox/process/examples/demo --field field/demo.json --wells A-1=P1,A-2=P2,B-1=P3,B-2=P4
```

Two more toolbox commands sit beside it, both needing the fluid's EOS package (standard library only, Python 3.12+):

* `black_oil_tables.py`: resim's PVT tables (`pvto.csv`, `pvdg.csv`, `pvtg.csv` with Rv) from a fluid file and its
  package by a CVD [Whitson and Torp], each stage's gas and oil taken through the separator (a `gor_flash_model`
  train) or one stage to standard conditions; also `cvd.csv` and `summary.json` (dew point, surface densities) for
  `run.py cvd-check`.
* `compositions.py`: the wells' **compositions** from a CVD of each fluid at the well-block pressure (reservoir gas
  and oil mixed to give the simulated rates exactly), and per well **tables against cumulative production**: rates,
  bottomhole and well-block pressure, productivity index, the produced stream's mole fractions, and the reservoir
  gas, oil and in-place compositions at the well. Unlike the profile's recombination it follows the gas getting
  leaner with depletion. Its text gives the method and assumptions.

```bash
python3 -m engineering_toolbox.process.interfaces.simulation3d.black_oil_tables --project <folder> \
    --fluid fluids/f.json --package fluids/packages/p.json --temperature 100 --separator fluids/sep.json --name f
python3 -m engineering_toolbox.process.interfaces.simulation3d.compositions --project <folder> <well_inflow.json> \
    --fluid main=fluids/f.json,fluids/packages/p.json,100,fluids/sep.json --water-package fluids/packages/p_w.json \
    --name case1
```

Results go to `<project>/out/simulation3d/`. The profile's composition carries the black-oil assumption (fixed separator gas and
oil): the oil rate (with vaporised oil, condensate included) and gas rate are recombined at their ratio, so a gas
condensate's well stream follows its producing CGR, but the separator gas and oil compositions stay fixed. The example pairs this oil field with the
toolbox's demo network, which was built for a deeper, lighter fluid (2400 m of vertical tubing): from the second year
its wells cannot lift this oil to the 30 bara plant inlet, which the network result shows.

## Limitations (it is deliberately simple)

* Cartesian grids only (no corner-point geometry, faults, LGRs or
  non-neighbour connections). Structure can be flat, dipping, a dome, or a depth
  map from a file; layers can follow a thickness map. Per-cell properties can come from files.
* Black oil (with vaporised oil if the gas table has Rv): no compositional
  effects beyond Rs and Rv (no lean-gas injection stripping by composition, no
  near-critical behaviour), no velocity-dependent relative permeability near
  wells (condensate banks are not stripped by high gas velocity), no hysteresis
  or thermal effects, a single PVT and SCAL region.
* Fetkovich aquifer only. Wells follow grid cells: a horizontal well is a staircase of
  completed cells, without friction or wellbore storage.
* A sparse direct solver is used, so it suits models up to roughly 10-20 thousand
  cells. The examples (675 cells) run in about 5 s per 20-year simulation.
* Like any reservoir model, the forecast is only as good as the input ranges.
  Parameters that are not in the uncertain list are treated as known.

## Code map

```
resim/ad.py          automatic differentiation (values + local Jacobians)
resim/pvt.py         black-oil PVT: correlations and tables
resim/relperm.py     Corey + Stone II relative permeability, capillary pressure
resim/grid.py        grid, structure, heterogeneity, transmissibilities
resim/equil.py       hydrostatic equilibrium initialisation
resim/wells.py       Peaceman wells, controls
resim/aquifer.py     Fetkovich aquifer
resim/simulator.py   fully implicit Newton solver, time stepping, reporting
resim/history.py     production data, history/forecast schedules, observations
resim/esmda.py       ES-MDA history matching, parallel ensemble runs
resim/diagnostics.py volumetrics, drive indices, P90/P50/P10 statistics, history-match diagnosis
resim/case.py        one run kept for a results page (run)
resim/blind.py       blind test of a history match (blind)
resim/cvd_check.py   one-cell depletion against an EOS CVD (cvd-check)
resim/wellhead.py    wellhead pressure from a fitted tubing relation (wellhead)
resim/config.py      configuration loading, overrides, overlays (make-case)
resim/export.py      well_inflow.json for engineering_toolbox
resim/plotting.py    figures
resim/workflow.py    the six-step workflow and report
resim/synthetic.py   synthetic production data from a "truth" model

resim/static/        building a static model from raw data (not used by the simulator itself)
  grdecl.py          read / write corner-point grids (COORD, ZCORN, ACTNUM, FAULTS) and properties
  surfaces.py        depth surfaces on a seismic lattice: read, sample, fill fault gaps from each side
  polygons.py        map-view polygons: read, point-in-polygon, segment crossing, mean strike
  gridding.py        corner-point grid from surfaces and fault polygons, extent, fault blocks (GridOptions)
  kriging.py         logs into cells, variogram fit, simple kriging (KrigingOptions)
  las.py             LAS 2.0 well logs

resim/fluids/        EOS PVT from lab reports to black-oil tables (not used by the simulator itself)
  eos.py             cubic EOS (PR78 or SRK) with volume shift: flash, stability, bubble point, LBC viscosity
  characterize.py    lab composition -> EOS components (C6+ correlations, plus split, lumping, BIPs)
  experiments.py     CME, differential liberation, separator, grading, black-oil tables through separators
  data/              EOS forms (PR78, SRK), pure-component properties, default BIPs, C6 boiling point (tables)
```
