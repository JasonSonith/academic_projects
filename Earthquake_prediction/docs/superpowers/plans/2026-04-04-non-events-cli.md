# Non-Events CLI + Run History Logging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `--non-events-only N` mode to `seismic_event_fetcher.py` for downloading pure-noise windows, and auto-log every run to `run_history.txt`.

**Architecture:** Add `log_run_history()` as a module-level helper, `fetch_non_events()` as a new method on `SeismicEventFetcher`, and wire four new CLI args into `main()`. Both `fetch_events()` and `fetch_non_events()` call `log_run_history()` at the end.

**Tech Stack:** Python 3.12, ObsPy, argparse, pathlib, datetime, pytest

---

## File Map

- Modify: `src/seismic_event_fetcher.py` — add `log_run_history()`, `fetch_non_events()`, new CLI args, call `log_run_history()` from `fetch_events()`
- Create: `tests/test_seismic_event_fetcher.py` — tests for `log_run_history()` and `fetch_non_events()`

---

### Task 1: Test `log_run_history()` — event and noise formats

**Files:**
- Create: `tests/test_seismic_event_fetcher.py`

- [ ] **Step 1: Create test file**

```python
# tests/test_seismic_event_fetcher.py
import pytest
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from seismic_event_fetcher import log_run_history
```

- [ ] **Step 2: Write failing test for event log format**

```python
def test_log_run_history_event(tmp_path):
    history_file = tmp_path / "run_history.txt"
    params = {
        'station': 'TATO', 'network': 'IU',
        'start': '2019-01-01', 'end': '2019-12-31',
        'min_mag': 4.0, 'max_mag': 7.0,
        'max_distance': 500, 'pre_event_minutes': 120,
        'max_events': 5,
    }
    log_run_history("Event", params, history_file)
    content = history_file.read_text()
    assert "=== Event Run:" in content
    assert "station=TATO network=IU" in content
    assert "start=2019-01-01 end=2019-12-31" in content
    assert "min-mag=4.0 max-mag=7.0 max-distance=500 pre-event-minutes=120" in content
    assert "purpose=event_files target=5_event" in content
```

- [ ] **Step 3: Write failing test for noise log format**

```python
def test_log_run_history_noise(tmp_path):
    history_file = tmp_path / "run_history.txt"
    params = {
        'station': 'TATO', 'network': 'IU',
        'non_event_start': '2019-01-01',
        'num_windows': 5,
        'duration_minutes': 120,
        'spacing_days': 7,
    }
    log_run_history("Noise", params, history_file)
    content = history_file.read_text()
    assert "=== Noise Run:" in content
    assert "station=TATO network=IU" in content
    assert "non-event-start=2019-01-01" in content
    assert "duration-minutes=120 spacing-days=7" in content
    assert "purpose=noise_files target=5_non_event" in content
    assert "min-mag" not in content
```

- [ ] **Step 4: Write failing test for append behavior**

```python
def test_log_run_history_appends(tmp_path):
    history_file = tmp_path / "run_history.txt"
    params = {
        'station': 'TATO', 'network': 'IU',
        'start': '2019-01-01', 'end': '2019-12-31',
        'min_mag': 4.0, 'max_mag': 7.0,
        'max_distance': 500, 'pre_event_minutes': 120,
        'max_events': 5,
    }
    log_run_history("Event", params, history_file)
    log_run_history("Event", params, history_file)
    content = history_file.read_text()
    assert content.count("=== Event Run:") == 2
```

- [ ] **Step 5: Run tests — expect ImportError or NameError (function not defined yet)**

```bash
cd /mnt/c/Users/Jason/workspace/Earthquake_prediction/academic_projects/Earthquake_prediction
source venv/bin/activate
pytest tests/test_seismic_event_fetcher.py -v
```

Expected: FAIL — `ImportError: cannot import name 'log_run_history'`

---

### Task 2: Implement `log_run_history()`

**Files:**
- Modify: `src/seismic_event_fetcher.py` — add function before `class SeismicEventFetcher`

- [ ] **Step 1: Add `log_run_history()` after imports, before the class**

Insert after line 37 (`warnings.filterwarnings('ignore', category=UserWarning)`):

```python
def log_run_history(mode: str, params: dict, history_file) -> None:
    """Append a run entry to run_history.txt."""
    from datetime import date
    today = date.today().strftime("%Y-%m-%d")
    history_file = Path(history_file)

    lines = [f"=== {mode} Run: {today} ===\n"]

    if mode == "Event":
        lines.append(
            f"station={params['station']} network={params['network']} "
            f"start={params['start']} end={params['end']}\n"
        )
        lines.append(
            f"min-mag={params['min_mag']} max-mag={params['max_mag']} "
            f"max-distance={params['max_distance']} "
            f"pre-event-minutes={params['pre_event_minutes']}\n"
        )
        lines.append(
            f"purpose=event_files target={params['max_events']}_event\n"
        )
    else:  # Noise
        lines.append(
            f"station={params['station']} network={params['network']} "
            f"non-event-start={params['non_event_start']}\n"
        )
        lines.append(
            f"duration-minutes={params['duration_minutes']} "
            f"spacing-days={params['spacing_days']}\n"
        )
        lines.append(
            f"purpose=noise_files target={params['num_windows']}_non_event\n"
        )

    lines.append("\n")

    with open(history_file, "a") as f:
        f.writelines(lines)
```

- [ ] **Step 2: Run tests — expect PASS**

```bash
pytest tests/test_seismic_event_fetcher.py::test_log_run_history_event \
       tests/test_seismic_event_fetcher.py::test_log_run_history_noise \
       tests/test_seismic_event_fetcher.py::test_log_run_history_appends -v
```

Expected: 3 PASSED

- [ ] **Step 3: Commit**

```bash
git add src/seismic_event_fetcher.py tests/test_seismic_event_fetcher.py
git commit -m "feat: add log_run_history() with tests"
```

---

### Task 3: Test `fetch_non_events()`

**Files:**
- Modify: `tests/test_seismic_event_fetcher.py`

- [ ] **Step 1: Write failing test for `fetch_non_events()` calling `process_non_event` N times**

```python
from unittest.mock import MagicMock, patch

def test_fetch_non_events_calls_process_non_event(tmp_path):
    from seismic_event_fetcher import SeismicEventFetcher
    fetcher = SeismicEventFetcher.__new__(SeismicEventFetcher)
    fetcher.station = "TATO"
    fetcher.network = "IU"
    fetcher.station_lat = 25.0
    fetcher.station_lon = 121.0
    fetcher.station_elevation = 100.0

    call_dates = []

    def fake_process_non_event(start_date, output_path, duration_minutes):
        call_dates.append(start_date)
        return True

    history_file = tmp_path / "run_history.txt"

    with patch.object(fetcher, 'process_non_event', side_effect=fake_process_non_event), \
         patch.object(fetcher, 'get_station_coordinates'):
        fetcher.fetch_non_events(
            start_date="2019-01-01",
            num_windows=3,
            duration_minutes=120,
            spacing_days=7,
            output_dir=str(tmp_path / "out"),
            history_file=history_file,
        )

    assert len(call_dates) == 3
    assert call_dates[0] == "2019-01-01"
    assert call_dates[1] == "2019-01-08"
    assert call_dates[2] == "2019-01-15"
```

- [ ] **Step 2: Write failing test for correct spacing with spacing_days=14**

```python
def test_fetch_non_events_spacing(tmp_path):
    from seismic_event_fetcher import SeismicEventFetcher
    fetcher = SeismicEventFetcher.__new__(SeismicEventFetcher)
    fetcher.station = "TATO"
    fetcher.network = "IU"
    fetcher.station_lat = 25.0
    fetcher.station_lon = 121.0
    fetcher.station_elevation = 100.0

    call_dates = []

    def fake_process_non_event(start_date, output_path, duration_minutes):
        call_dates.append(start_date)
        return True

    history_file = tmp_path / "run_history.txt"

    with patch.object(fetcher, 'process_non_event', side_effect=fake_process_non_event), \
         patch.object(fetcher, 'get_station_coordinates'):
        fetcher.fetch_non_events(
            start_date="2019-03-01",
            num_windows=2,
            duration_minutes=120,
            spacing_days=14,
            output_dir=str(tmp_path / "out"),
            history_file=history_file,
        )

    assert call_dates[0] == "2019-03-01"
    assert call_dates[1] == "2019-03-15"
```

- [ ] **Step 3: Run tests — expect FAIL (method not defined)**

```bash
pytest tests/test_seismic_event_fetcher.py::test_fetch_non_events_calls_process_non_event \
       tests/test_seismic_event_fetcher.py::test_fetch_non_events_spacing -v
```

Expected: FAIL — `AttributeError: 'SeismicEventFetcher' object has no attribute 'fetch_non_events'`

---

### Task 4: Implement `fetch_non_events()`

**Files:**
- Modify: `src/seismic_event_fetcher.py` — add method to `SeismicEventFetcher` after `fetch_events()`

- [ ] **Step 1: Add `fetch_non_events()` method**

Add after `fetch_events()` (after line ~701, before `def main()`):

```python
def fetch_non_events(
    self,
    start_date: str,
    num_windows: int,
    duration_minutes: float,
    spacing_days: int,
    output_dir: str,
    history_file=None,
) -> None:
    """Download N pure-noise windows, spaced spacing_days apart."""
    # datetime and timedelta already imported at module level
    print("=" * 80)
    print("SEISMIC EVENT FETCHER — NOISE-ONLY MODE")
    print("=" * 80)

    self.get_station_coordinates()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    current_date = start_date
    successful = 0

    for i in range(num_windows):
        print(f"\n{'=' * 80}")
        print(f"Non-event window {i + 1}/{num_windows}  start={current_date}")
        print(f"{'=' * 80}")

        if self.process_non_event(current_date, output_path, duration_minutes):
            successful += 1

        # Advance by spacing_days
        dt = datetime.strptime(current_date, "%Y-%m-%d")
        current_date = (dt + timedelta(days=spacing_days)).strftime("%Y-%m-%d")

    print(f"\nCompleted: {successful}/{num_windows} windows downloaded")
    print(f"Output directory: {output_path.absolute()}")

    if history_file is None:
        history_file = Path(__file__).parent.parent / "run_history.txt"

    params = {
        'station': self.station,
        'network': self.network,
        'non_event_start': start_date,
        'num_windows': num_windows,
        'duration_minutes': duration_minutes,
        'spacing_days': spacing_days,
    }
    log_run_history("Noise", params, history_file)
```

- [ ] **Step 2: Run tests — expect PASS**

```bash
pytest tests/test_seismic_event_fetcher.py::test_fetch_non_events_calls_process_non_event \
       tests/test_seismic_event_fetcher.py::test_fetch_non_events_spacing -v
```

Expected: 2 PASSED

- [ ] **Step 3: Commit**

```bash
git add src/seismic_event_fetcher.py tests/test_seismic_event_fetcher.py
git commit -m "feat: add fetch_non_events() method with tests"
```

---

### Task 5: Wire CLI args, routing, and `log_run_history` into `fetch_events()`

**Files:**
- Modify: `src/seismic_event_fetcher.py` — update `main()` and `fetch_events()`

- [ ] **Step 1: Add `log_run_history()` call at the end of `fetch_events()`**

`fetch_events()` ends at line ~701 with the summary print block. Add after the final `print("="*80)`:

```python
    # Log to run_history.txt
    history_file = Path(__file__).parent.parent / "run_history.txt"
    log_run_history("Event", {
        'station': self.station,
        'network': self.network,
        'start': start_date,
        'end': end_date,
        'min_mag': min_magnitude,
        'max_mag': max_magnitude,
        'max_distance': max_distance_km,
        'pre_event_minutes': pre_event_minutes,
        'max_events': max_events if max_events is not None else len(events),
    }, history_file)
```

- [ ] **Step 2: Add new CLI args to `main()`**

In `main()`, after the existing argument definitions (after line ~729, before `args = parser.parse_args()`):

```python
    # Non-event mode arguments
    parser.add_argument('--non-events-only', type=int, default=None,
                        help='Download N noise-only windows (skips earthquake search)')
    parser.add_argument('--non-event-start', type=str, default=None,
                        help='Start date for non-event windows (YYYY-MM-DD). Required with --non-events-only')
    parser.add_argument('--non-event-duration-minutes', type=float, default=120,
                        help='Duration of each noise window in minutes (default: 120)')
    parser.add_argument('--non-event-spacing-days', type=int, default=7,
                        help='Days between successive noise window start times (default: 7)')
```

- [ ] **Step 3: Add routing logic in `main()` after `args = parser.parse_args()`**

Replace the existing fetcher creation + `fetcher.fetch_events(...)` block (lines ~737–756) with:

```python
    args = parser.parse_args()

    fetcher = SeismicEventFetcher(
        station=args.station,
        network=args.network,
        location=args.location,
        channel=args.channel,
        data_center=args.data_center
    )

    if args.non_events_only is not None:
        if args.non_event_start is None:
            parser.error("--non-event-start is required when using --non-events-only")
        fetcher.fetch_non_events(
            start_date=args.non_event_start,
            num_windows=args.non_events_only,
            duration_minutes=args.non_event_duration_minutes,
            spacing_days=args.non_event_spacing_days,
            output_dir=args.output_dir,
        )
    else:
        fetcher.fetch_events(
            start_date=args.start_date,
            end_date=args.end_date,
            min_magnitude=args.min_magnitude,
            max_magnitude=args.max_magnitude,
            max_distance_km=args.max_distance,
            output_dir=args.output_dir,
            pre_event_minutes=args.pre_event_minutes,
            post_event_minutes=args.post_event_minutes,
            max_events=args.max_events,
        )
```

- [ ] **Step 4: Run full test suite**

```bash
pytest tests/test_seismic_event_fetcher.py -v
```

Expected: all tests PASS

- [ ] **Step 5: Smoke-test CLI help**

```bash
source venv/bin/activate
python src/seismic_event_fetcher.py --help
```

Expected: output shows `--non-events-only`, `--non-event-start`, `--non-event-duration-minutes`, `--non-event-spacing-days` in the help text.

- [ ] **Step 6: Commit**

```bash
git add src/seismic_event_fetcher.py
git commit -m "feat: wire --non-events-only CLI args and log_run_history into fetch_events"
```

---

### Task 6: Run the fetcher — 5 events + 5 non-events

- [ ] **Step 1: Run event fetch (5 events, 120-min pre-event noise)**

```bash
source venv/bin/activate
python src/seismic_event_fetcher.py \
    --station TATO --network IU \
    --start-date 2019-01-01 --end-date 2019-12-31 \
    --min-magnitude 4.0 --max-magnitude 7.0 \
    --max-distance 500 \
    --pre-event-minutes 120 \
    --max-events 5 \
    --output-dir csv/raw_files/unprocessed
```

Expected: 5 event directories created under `csv/raw_files/unprocessed/`, `run_history.txt` updated with `=== Event Run: 2026-04-04 ===` entry.

- [ ] **Step 2: Run non-event fetch (5 windows, 120 min each, 7-day spacing)**

```bash
python src/seismic_event_fetcher.py \
    --station TATO --network IU \
    --non-events-only 5 \
    --non-event-start 2018-01-01 \
    --non-event-duration-minutes 120 \
    --non-event-spacing-days 7 \
    --output-dir csv/raw_files/unprocessed
```

Expected: 5 `_non_event` directories created, `run_history.txt` updated with `=== Noise Run: 2026-04-04 ===` entry.

- [ ] **Step 3: Verify run_history.txt**

```bash
cat run_history.txt
```

Expected: two new entries appended after existing entries — one Event Run and one Noise Run dated 2026-04-04.

- [ ] **Step 4: Final commit**

```bash
git add run_history.txt
git commit -m "data: run 5-event and 5-non-event fetch, log run history"
```
