# Non-Events CLI + Run History Logging — Design Spec

**Date:** 2026-04-04
**Scope:** `src/seismic_event_fetcher.py`

## Goal

Add a `--non-events-only N` mode to download N pure-noise windows without running an earthquake search, and add automatic `run_history.txt` logging to both event and non-event runs.

## CLI Changes

Two new execution modes (existing event mode is unchanged):

```
# Event run (unchanged)
python src/seismic_event_fetcher.py \
    --station TATO --network IU \
    --start-date 2019-01-01 --end-date 2019-12-31 \
    --min-magnitude 4.0 --max-magnitude 7.0 \
    --max-events 5 --pre-event-minutes 120

# Non-event run (new)
python src/seismic_event_fetcher.py \
    --station TATO --network IU \
    --non-events-only 5 \
    --non-event-start 2019-01-01 \
    --non-event-duration-minutes 120 \
    --non-event-spacing-days 7
```

### New Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--non-events-only` | int | — | Triggers noise-only mode; value = number of windows |
| `--non-event-start` | str | — | Required with `--non-events-only`. Start date (YYYY-MM-DD) |
| `--non-event-duration-minutes` | float | 120 | Duration of each noise window in minutes |
| `--non-event-spacing-days` | int | 7 | Days between successive window start times |

## New Method: `fetch_non_events()`

```python
def fetch_non_events(
    self,
    start_date: str,
    num_windows: int,
    duration_minutes: float,
    spacing_days: int,
    output_dir: str,
) -> None
```

1. Calls `get_station_coordinates()` to populate `self.station_lat/lon/elevation`
2. Loops `num_windows` times:
   - Calls existing `process_non_event(current_start, output_path, duration_minutes)`
   - Advances `current_start` by `spacing_days` days
3. Calls `log_run_history("Noise", params, output_dir)` at the end

## New Function: `log_run_history()`

```python
def log_run_history(mode: str, params: dict, output_dir: str) -> None
```

- Appends to `run_history.txt` in the project root (creates if missing)
- Format matches existing entries exactly:

```
=== Noise Run: YYYY-MM-DD ===
station=TATO network=IU start=2019-01-01 end=2019-12-31
min-mag=6.5 max-mag=9.0 max-distance=500 pre-event-minutes=60
purpose=noise_files target=5_non_event

=== Event Run: YYYY-MM-DD ===
station=TATO network=IU start=2019-01-01 end=2019-12-31
min-mag=4.0 max-mag=7.0 max-distance=500 pre-event-minutes=120
purpose=event_files target=5_event
```

- `mode` controls the header label ("Event" or "Noise")
- Only fields relevant to the run mode are written (no `min-mag` for noise runs)
- Called at the end of both `fetch_events()` and `fetch_non_events()`

## Data Output

Each non-event window → `output_dir/<YYYY-MM-DD_HH-MM-SS>_non_event/`
- One CSV per channel (existing `process_non_event` output structure)
- 120 min × 60 sec × 100 Hz = 720,000 rows per channel per window
- 5 windows → 5 directories

## What Does Not Change

- `fetch_events()` logic, output format, and directory structure
- `process_non_event()` internals
- All existing CLI arguments
