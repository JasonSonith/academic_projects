# USGS Catalog Time-Trend Visualization — Design

**Date:** 2026-05-31
**Status:** Approved (pending spec review)

## Purpose

Produce static PNG charts showing **time trends** from USGS earthquake catalog
feeds (`all_day.csv` / `all_week.csv` / `all_month.csv`). This is statistical
visualization of an earthquake *catalog* (one row per quake), which is a
different data type from the seismic *waveform* data handled by
`src/preprocess.py`. It therefore gets its own standalone module and does not
touch the waveform pipeline.

## Input data

USGS catalog CSV with columns:
`time, latitude, longitude, depth, mag, magType, nst, gap, dmin, rms, net, id,
updated, place, type, horizontalError, depthError, magError, magNst, status,
locationSource, magSource`

Each row is one earthquake. Relevant columns for this work: `time`, `mag`,
`type`. Primary file: `all_month.csv` (longest time span, ~30 days).

## Approach

**Approach B — simple function-based script.** Plain functions in one module,
no class. Chosen over a class-based design for minimal boilerplate given the
small, fixed set of charts.

## File & structure

New file: `Earthquake_prediction/src/catalog_trends.py`

Functions:
- `load_catalog(path)` → cleaned, sorted DataFrame
- `bucket_by_period(df, freq)` → per-period aggregates (count, summed energy)
- `plot_frequency(...)` → frequency PNG
- `plot_magnitude(...)` → magnitude-over-time PNG
- `plot_cumulative(...)` → cumulative-count PNG
- `plot_energy(...)` → energy-release PNG
- `main()` → wires it together; run via `python src/catalog_trends.py`

## Data loading & cleaning (`load_catalog`)

1. Read the CSV with pandas.
2. Parse `time` (ISO8601 UTC) → datetime column; sort ascending by time.
3. Drop rows with missing `mag`.
4. Filter to `type == "earthquake"` only (drops quarry blasts, explosions, ice
   quakes, etc.). Decided: earthquakes only.

## Charts

All daily by default; a `freq` argument switches to hourly (`'D'` → `'h'`).
Saved as PNG via the matplotlib `Agg` backend (no GUI), `dpi=150`, with titles
and axis labels, consistent with `src/preprocess.py`.

1. **Event frequency** — bar chart, count of quakes per day.
2. **Magnitude over time** — scatter, each quake's `mag` vs. its `time`.
3. **Cumulative count** — step line, running total of quakes over the period.
4. **Energy release per day** — convert each `mag` to energy via
   `E = 10^(1.5*mag + 4.8)` joules, sum per day, bar chart on a log y-axis.

## Config & output

- **Input path:** variable at the top of `main()`, defaulting to
  `C:\Users\pnand\OneDrive\Nando.png\Raw Datasets\all_month.csv`.
- **Granularity:** `freq='D'` (daily) default; `'h'` for hourly.
- **Output:** a `graphs/` subfolder next to the input CSV
  (`Raw Datasets/graphs/`). Four PNGs: `frequency.png`, `magnitude.png`,
  `cumulative.png`, `energy.png`.

## Error handling

- Clear error if the input file is missing or empty.
- Guard against an empty DataFrame after filtering (e.g. all non-earthquake
  events) — print a message instead of crashing.

## Testing / verification

No formal test suite exists in this project. Verify by running on the real
`all_month.csv` and confirming four non-empty PNGs are produced in the output
folder.

## Out of scope (YAGNI)

- Maps, magnitude histograms, depth analysis (can be added later).
- Comparing `all_day` / `all_week` / `all_month` against each other.
- Interactive / HTML output.
- ML feature engineering.
