# Changing resim

resim is one simulator shared by every case that uses it: the examples, past field cases and future ones.
It may be changed whenever a case shows a limitation or a bug, but every change must keep it working for
all of them. These rules apply to people and to coding agents alike.

## 1. What goes where

* **resim** holds general reservoir-engineering capability: physics, numerics, input formats, workflow
  tools. Nothing in it may name or assume a particular field.
* **resim/static** and **resim/fluids** hold the general tools for building a model's inputs from raw
  data: grids from surfaces and faults, kriging of logs, file formats (static); EOS characterisation,
  lab-experiment simulation and black-oil tables (fluids). The simulator never imports them, so a
  change there cannot change a simulation result; they still need tests and a CHANGELOG entry.
* **A case's own repository** holds everything specific to that field: building the grid and properties,
  converting its production data, its config. A case never copies or forks resim's code; it runs resim.

## 2. Compatibility

* A config that runs today must run after the change and give **the same results**, unless the change
  fixes a bug (see 5).
* New behaviour is **opt-in**: a new config key, with a default that reproduces the old behaviour.
  Existing keys keep their meaning and units.
* Do not rename or remove a key, a command, an output file or a column. If one must go, keep the old
  form working with a deprecation message for at least one release.
* Output formats are read by other tools (results pages, engineering_toolbox): add columns or files,
  do not change existing ones.

## 3. Coefficients live in tables, not in code

* A number that could reasonably differ between cases (a tolerance, a limit, a correlation constant, a
  default end point) is not written inside a function. It goes in one named table of defaults, and the
  function reads it from there. `SimOptions` in `simulator.py` is the pattern: every time-step and
  Newton setting is a field with its default, and a case overrides any of them under `simulation:` in
  its config.
* A case changes a value through its config, never by editing the table. Editing a default in the table
  changes every case, so it is a result-changing change (section 5).
* Physical constants and published correlation coefficients may stay as named module constants (e.g.
  `GRAVITY`, `DARCY`), with their source in a comment.

## 4. Tests

* Every change comes with a test in `tests/`: a check against an analytical solution where one exists,
  otherwise a small case that pins down the new behaviour. A new Jacobian term needs the
  finite-difference Jacobian check (`test_jacobian.py`).
* `uv run pytest tests` must pass in full before the change is used for any case results.
* Run `uv run python run.py simulate examples/oil_reservoir/config.yaml` and compare its
  `4_base_case/field_results.csv` with the stored one: unchanged unless the change is a bug fix.

## 5. Bug fixes that change results

State the fix, why the old results were wrong, and which outputs move, in `CHANGELOG.md`. Refresh the
stored example results in the same change.

## 6. Documentation

* Every new config key goes in `README.md` (what it does, units, default) and in the docstring of the
  function that reads it.
* A new limitation found, or an old one removed: update README's *Limitations* section.

## 7. Performance changes

Numerical options (solver, ordering, time-step control) keep the current behaviour as the default unless
the new one is better on every example **and** gives the same results within the tests' tolerances;
record the timings in `CHANGELOG.md`.

## 8. Version control

One logical change per commit, with the reason in the message; a case's commits never touch resim and
resim's never touch a case. Commit only when the repository owner asks.
