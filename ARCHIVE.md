# Archive note (2026-12-05)

This folder is the latest resim, copied from the engineering toolbox: branch `res-prob-sim`, commit `acdf7af9`, path
`engineering_toolbox/process/reservoir/simulation3d/`. The simulator, its tests and examples are file-for-file the same
as that commit (exported with `git archive`). The previous copy of this folder (20 Nov 2026) is in
`../simple_reservoir_sim_backup_2026-11-20.zip`.

| What | Where |
|---|---|
| Simulator: black-oil with Rv, wells, aquifers, faults with throws, regions | `resim/` |
| History matching (ES-MDA ensemble) and P90/P50/P10 forecast | `resim/esmda.py`, `resim/workflow.py` |
| Case overlays, deterministic runs, diagnose, blind test, CVD check, wellhead pressure | `resim/case.py`, `resim/diagnostics.py`, `resim/blind.py`, `resim/cvd_check.py`, `resim/wellhead.py` (commands in `resim/cli.py`) |
| Tests: 24 test files and `conftest.py`, 77 tests (all pass, checked 2026-12-05) | `tests/` |
| Examples (oil, gas, PVT tables) | `examples/` |
| Field scripts of the Ærfugl history match (confidential, kept out of git) | `field_scripts/aerfugl/` (see its README) |

Run: `uv sync`, then `uv run python run.py workflow examples/oil_reservoir/config.yaml`;
tests with `uv run pytest tests`.
