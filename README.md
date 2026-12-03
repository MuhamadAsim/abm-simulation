# Child Protection Agent-Based Model (cpabm)

A single-child Agent-Based Model (ABM) built in Python with Mesa 3.x to simulate daily child routines across home, school, and park locations in 5-minute steps. Known individuals and a stranger agent interact with the focal child via weighted trust edges, while a decoupled detection pipeline models time-varying baselines, composite anomaly scores, EWMA smoothing, and green/yellow/red alert thresholds for Monte Carlo calibration.

## Setup

Using `uv` (recommended):

```bash
uv sync
```

Verify the package imports cleanly:

```bash
uv run python -c "import cpabm; print('ok')"
```

## Running Tests & Checks

```bash
# Run test suite
uv run pytest -q

# Lint
uv run ruff check .

# Static type check
uv run mypy src
```

Or via `make`: `make install`, `make test`, `make lint`, `make typecheck`.

## Project Structure & Design Mapping

| Folder / Module | Responsibility | Design Step |
| --- | --- | --- |
| `configs/` | All tunable simulation, baseline, detection, stranger, and calibration parameters | Step 1 (Setup & Config) |
| `src/cpabm/environment/` | Discrete simulation clock and location definitions (home, school, park) | Step 2 (Environment & Clock) |
| `src/cpabm/trust/` | NetworkX-backed weighted trust edges in `[0, 1]` | Step 3 (Trust Network) |
| `src/cpabm/agents/` | Focal child, known individuals (parent, teacher, friend), and stranger agents | Step 4 (Agents & Policies) |
| `src/cpabm/model.py` | Mesa 3 `Model` owning agents, locations, clock, and `step()` | Step 4 (Model Assembly) |
| `src/cpabm/recording/` | Per-step factor logging into structured `pandas.DataFrame` records | Step 5 (Observation Recording) |
| `src/cpabm/baseline/` | Pure Python/NumPy context keys and EW mean/variance baseline (no Mesa) | Step 6 (Time-Varying Baseline) |
| `src/cpabm/detection/` | Pure Python/NumPy deviation, composite score, EWMA, and thresholds (no Mesa) | Step 7 (Anomaly Detection) |
| `src/cpabm/scenarios/` | School and park scenario setup and tipping-point rules | Step 8 (Scenarios) |
| `src/cpabm/calibration/` | Parallel Monte Carlo execution (`joblib`) and ARL0 threshold calibration | Step 9 (Calibration) |
| `src/cpabm/analysis/` | Detection delay, false alarm / ARL0 metrics, and diagnostic plots | Step 10 (Analysis & Plotting) |
| `experiments/` | Runnable pipeline scripts (`01_burn_in.py`, `02_calibrate.py`, `03_stranger_tests.py`) | Steps 6–10 (Experiments) |
| `tests/` | Unit and smoke tests for configuration, model, baseline, and detection | All Steps |
