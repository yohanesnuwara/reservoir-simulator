# Changelog

Changes to resim that affect results, defaults or performance, and new tools (see CONTRIBUTING.md,
sections 5 and 7). Before adding an entry, check the latest release (`git tag -l`, `gh release list`):
entries go under "Unreleased" until the next release takes them.

## Unreleased (since v0.1.0)

Added
* `resim.static`: tools to build a static model from raw data, for any field. They are not used by the
  simulator, so no simulation result changes.
  * `grdecl`: read / write corner-point grids (SPECGRID, COORD, ZCORN, ACTNUM, FAULTS) and cell
    properties.
  * `surfaces`: depth surfaces on a seismic lattice; read inline / crossline / x / y / z exports,
    sample, blank fault gaps and refill them from each side.
  * `polygons`: map-view polygons; read, point-in-polygon, segment crossing, mean strike, move a point
    out of a gap to its own side.
  * `gridding`: a corner-point grid with vertical pillars from top / base surfaces and fault polygons
    (faults as steps, FAULTS records, proportional layers), model extent by connectivity, fault blocks.
    Choices in `GridOptions`.
  * `kriging`: well-log samples into cells (arithmetic / harmonic K, net averages), nested variogram
    fit in stratigraphic space, simple kriging with kriging SD, vertical trends. Choices in
    `KrigingOptions`.
  * `las`: LAS 2.0 well logs.
  * Tests: `tests/test_static_gridding.py`, `tests/test_static_kriging.py`.
* `resim.fluids`: equation-of-state PVT for building black-oil tables from laboratory reports, for any field.
  Not used by the simulator (it reads black-oil tables), so no simulation result changes.
  * `eos`: two-parameter cubic EOS, Peng-Robinson (1978, default) or Soave-Redlich-Kwong, constants in
    `data/eos_forms.csv`; Peneloux volume shift (optionally temperature-dependent); stability test (its K estimate
    starts the flash strictly inside the two-phase region), two-phase flash, bubble point, Lohrenz-Bray-Clark
    viscosity.
  * `characterize`: lab composition to an EOS fluid: C6+ fractions from M and SG (Soreide Tb, Kesler-Lee Tc, Pc,
    omega, Hall-Yarborough Vc; Katz-Firoozabadi Tb below Soreide's range, `data/scn_boiling_points.csv`), gamma
    split of a plus fraction, lumping, default BIPs (Chueh-Prausnitz A can be overridden for tuning). Component
    data and BIPs in `resim/fluids/data/*.csv`.
  * `experiments`: CME, differential liberation, separator test, single flash, isothermal gravity grading, and
    black-oil tables through a separator train (saturated p, Rs, Bo, mu_o; gas Bg, mu_g; co, c_mu between Pb and a
    chosen pressure).
  * Tests: `tests/test_fluids.py`.
* CONTRIBUTING.md: the rules for changing resim without breaking other cases.
* README code map lists `resim/static` and `resim/fluids`.

## v0.1.0 (2026-12-05)

First release: commit f79dc28 ("commit reservoir simulator work").
