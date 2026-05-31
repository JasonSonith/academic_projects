# USGS Catalog Time-Trend Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone script that turns a USGS earthquake catalog CSV into four static PNG time-trend charts.

**Architecture:** A single function-based module `src/catalog_trends.py`. Pure functions (`load_catalog`, `magnitude_to_energy`, `bucket_by_period`) handle data cleaning and aggregation and are unit-tested with pytest. Four plotting functions render PNGs via the matplotlib `Agg` backend. `main()` wires them together and points at the user's catalog file.

**Tech Stack:** Python 3, pandas 3.0, numpy 2.4, matplotlib 3.10 (`Agg` backend), pytest.

---

## File Structure

- Create: `src/catalog_trends.py` — the whole module (loading, aggregation, plotting, `main`).
- Create: `tests/test_catalog_trends.py` — unit tests for the pure functions and PNG-output checks.

## Conventions (match existing project)

- Tests import the module with:
  ```python
  import sys
  from pathlib import Path
  sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
  from catalog_trends import ...
  ```
- matplotlib must select the `Agg` backend **before** importing `pyplot`:
  ```python
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  ```
- Run tests from the `Earthquake_prediction/` directory: `pytest tests/test_catalog_trends.py -v`

---

### Task 1: `load_catalog` — read, clean, filter

**Files:**
- Create: `tests/test_catalog_trends.py`
- Create: `src/catalog_trends.py`

- [ ] **Step 1: Write the failing test**

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
from catalog_trends import load_catalog

CSV_TEXT = (
    "time,mag,type\n"
    "2026-05-02T09:00:00.000Z,4.0,earthquake\n"   # later time, listed first
    "2026-05-01T10:00:00.000Z,2.5,earthquake\n"   # earlier time
    "2026-05-01T11:00:00.000Z,,earthquake\n"      # missing mag -> dropped
    "2026-05-02T12:00:00.000Z,1.0,quarry blast\n" # not earthquake -> dropped
)

def test_load_catalog_cleans_and_filters(tmp_path):
    csv = tmp_path / "all_month.csv"
    csv.write_text(CSV_TEXT)

    df = load_catalog(csv)

    # 2 rows survive (missing-mag and quarry-blast removed)
    assert len(df) == 2
    # only earthquakes remain
    assert set(df["type"]) == {"earthquake"}
    # no missing magnitudes
    assert df["mag"].isna().sum() == 0
    # sorted ascending by time
    assert list(df["time"]) == sorted(df["time"])
    # time column is real datetime
    assert pd.api.types.is_datetime64_any_dtype(df["time"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_catalog_trends.py::test_load_catalog_cleans_and_filters -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'catalog_trends'` (or `ImportError` on `load_catalog`).

- [ ] **Step 3: Write minimal implementation**

Create `src/catalog_trends.py`:

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from pathlib import Path


def load_catalog(path):
    """Read a USGS catalog CSV; return earthquakes-only, mag-present, time-sorted."""
    df = pd.read_csv(path)
    df['time'] = pd.to_datetime(df['time'], utc=True, format='ISO8601')
    df = df.dropna(subset=['mag'])
    df = df[df['type'] == 'earthquake']
    df = df.sort_values('time').reset_index(drop=True)
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_catalog_trends.py::test_load_catalog_cleans_and_filters -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_catalog_trends.py src/catalog_trends.py
git commit -m "feat: add load_catalog for USGS catalog cleaning"
```

---

### Task 2: `magnitude_to_energy` — magnitude → joules

**Files:**
- Modify: `tests/test_catalog_trends.py`
- Modify: `src/catalog_trends.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_catalog_trends.py`:

```python
import pytest
from catalog_trends import magnitude_to_energy

def test_magnitude_to_energy_scalar():
    # E = 10^(1.5*mag + 4.8); mag 4.0 -> 10^10.8
    assert magnitude_to_energy(4.0) == pytest.approx(10 ** 10.8)

def test_magnitude_to_energy_vectorized():
    out = magnitude_to_energy(pd.Series([4.0, 5.0]))
    assert out.iloc[0] == pytest.approx(10 ** 10.8)
    assert out.iloc[1] == pytest.approx(10 ** 12.3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_catalog_trends.py -k magnitude_to_energy -v`
Expected: FAIL with `ImportError: cannot import name 'magnitude_to_energy'`.

- [ ] **Step 3: Write minimal implementation**

Add to `src/catalog_trends.py` (after `load_catalog`):

```python
def magnitude_to_energy(mag):
    """Gutenberg-Richter energy in joules: E = 10^(1.5*mag + 4.8)."""
    return 10.0 ** (1.5 * mag + 4.8)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_catalog_trends.py -k magnitude_to_energy -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add tests/test_catalog_trends.py src/catalog_trends.py
git commit -m "feat: add magnitude_to_energy conversion"
```

---

### Task 3: `bucket_by_period` — per-period count and energy

**Files:**
- Modify: `tests/test_catalog_trends.py`
- Modify: `src/catalog_trends.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_catalog_trends.py`:

```python
from catalog_trends import bucket_by_period

def test_bucket_by_period_daily():
    df = pd.DataFrame({
        'time': pd.to_datetime([
            '2026-05-01T10:00:00Z', '2026-05-01T20:00:00Z',  # 2 on day 1
            '2026-05-02T09:00:00Z',                          # 1 on day 2
        ], utc=True),
        'mag': [4.0, 4.0, 5.0],
    })

    buckets = bucket_by_period(df, freq='D')

    # one row per day present
    assert len(buckets) == 2
    # counts per day
    assert list(buckets['count']) == [2, 1]
    # energy on day 1 = 2 * 10^10.8
    assert buckets['energy'].iloc[0] == pytest.approx(2 * 10 ** 10.8)
    # energy on day 2 = 10^12.3
    assert buckets['energy'].iloc[1] == pytest.approx(10 ** 12.3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_catalog_trends.py -k bucket_by_period -v`
Expected: FAIL with `ImportError: cannot import name 'bucket_by_period'`.

- [ ] **Step 3: Write minimal implementation**

Add to `src/catalog_trends.py`:

```python
def bucket_by_period(df, freq='D'):
    """Resample to per-period count and summed energy. Index = period start."""
    work = df.copy()
    work['energy'] = magnitude_to_energy(work['mag'])
    grouped = work.set_index('time').resample(freq)
    buckets = grouped.agg(count=('mag', 'size'), energy=('energy', 'sum'))
    # keep only periods that actually have events
    buckets = buckets[buckets['count'] > 0]
    return buckets
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_catalog_trends.py -k bucket_by_period -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_catalog_trends.py src/catalog_trends.py
git commit -m "feat: add bucket_by_period aggregation"
```

---

### Task 4: Plotting functions — four PNGs

**Files:**
- Modify: `tests/test_catalog_trends.py`
- Modify: `src/catalog_trends.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_catalog_trends.py`:

```python
from catalog_trends import (
    plot_frequency, plot_magnitude, plot_cumulative, plot_energy,
)

def _sample_df():
    return pd.DataFrame({
        'time': pd.to_datetime([
            '2026-05-01T10:00:00Z', '2026-05-01T20:00:00Z',
            '2026-05-02T09:00:00Z',
        ], utc=True),
        'mag': [4.0, 4.0, 5.0],
    })

def test_plots_produce_pngs(tmp_path):
    df = _sample_df()
    buckets = bucket_by_period(df, freq='D')

    plot_frequency(buckets, tmp_path)
    plot_magnitude(df, tmp_path)
    plot_cumulative(df, tmp_path)
    plot_energy(buckets, tmp_path)

    for name in ('frequency.png', 'magnitude.png', 'cumulative.png', 'energy.png'):
        f = tmp_path / name
        assert f.exists(), f"{name} not created"
        assert f.stat().st_size > 0, f"{name} is empty"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_catalog_trends.py -k plots_produce_pngs -v`
Expected: FAIL with `ImportError` on the plot functions.

- [ ] **Step 3: Write minimal implementation**

Add to `src/catalog_trends.py`:

```python
def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, dpi=150)
    plt.close(fig)


def plot_frequency(buckets, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(buckets.index, buckets['count'], width=0.8, color='steelblue')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Date')
    ax.set_ylabel('Number of earthquakes')
    ax.set_title('Earthquake frequency over time')
    fig.tight_layout()
    _save(fig, out_dir, 'frequency.png')


def plot_magnitude(df, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.scatter(df['time'], df['mag'], s=10, color='darkred', alpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Time')
    ax.set_ylabel('Magnitude')
    ax.set_title('Magnitude over time')
    fig.tight_layout()
    _save(fig, out_dir, 'magnitude.png')


def plot_cumulative(df, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    cumulative = np.arange(1, len(df) + 1)
    ax.step(df['time'], cumulative, where='post', color='seagreen')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Time')
    ax.set_ylabel('Cumulative number of earthquakes')
    ax.set_title('Cumulative earthquake count')
    fig.tight_layout()
    _save(fig, out_dir, 'cumulative.png')


def plot_energy(buckets, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(buckets.index, buckets['energy'], width=0.8, color='darkorange')
    ax.set_yscale('log')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Date')
    ax.set_ylabel('Energy released (joules, log scale)')
    ax.set_title('Seismic energy release over time')
    fig.tight_layout()
    _save(fig, out_dir, 'energy.png')
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_catalog_trends.py -k plots_produce_pngs -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_catalog_trends.py src/catalog_trends.py
git commit -m "feat: add four time-trend plotting functions"
```

---

### Task 5: `main()` and real-data verification

**Files:**
- Modify: `src/catalog_trends.py`

- [ ] **Step 1: Add `main()` and entry point**

Add to the end of `src/catalog_trends.py`:

```python
def main():
    # Path to the USGS catalog CSV. Change this to point at your data.
    input_path = Path(r"C:\Users\pnand\OneDrive\Nando.png\Raw Datasets\all_month.csv")
    freq = 'D'  # 'D' = daily, 'h' = hourly

    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        return

    df = load_catalog(input_path)
    if df.empty:
        print("No earthquake rows after cleaning/filtering — nothing to plot.")
        return

    out_dir = input_path.parent / 'graphs'
    buckets = bucket_by_period(df, freq=freq)

    plot_frequency(buckets, out_dir)
    plot_magnitude(df, out_dir)
    plot_cumulative(df, out_dir)
    plot_energy(buckets, out_dir)

    print(f"Plotted {len(df)} earthquakes ({freq} buckets) → {out_dir}")


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Run the full test suite**

Run: `pytest tests/test_catalog_trends.py -v`
Expected: all tests PASS.

- [ ] **Step 3: Run on the real catalog**

Run: `python src/catalog_trends.py`
Expected: prints `Plotted N earthquakes (D buckets) → ...\Raw Datasets\graphs`

- [ ] **Step 4: Confirm the PNGs exist and are non-empty**

Run: `python -c "from pathlib import Path; d=Path(r'C:\Users\pnand\OneDrive\Nando.png\Raw Datasets\graphs'); [print(p.name, p.stat().st_size) for p in d.glob('*.png')]"`
Expected: four files (`frequency.png`, `magnitude.png`, `cumulative.png`, `energy.png`) each with size > 0.

- [ ] **Step 5: Commit**

```bash
git add src/catalog_trends.py
git commit -m "feat: add main entry point and wire up catalog trends"
```

---

## Self-Review

**Spec coverage:**
- Standalone function-based module → Tasks 1-5 (`src/catalog_trends.py`, no class). ✓
- Load + parse time + sort + drop missing mag + filter earthquakes-only → Task 1. ✓
- Event frequency chart → Task 4 `plot_frequency`. ✓
- Magnitude over time → Task 4 `plot_magnitude`. ✓
- Cumulative count → Task 4 `plot_cumulative`. ✓
- Energy release (E = 10^(1.5·mag+4.8), log y) → Tasks 2 + 4 `plot_energy`. ✓
- Daily default, hourly switch → `freq` arg in `bucket_by_period` and `main`. ✓
- PNG output to `graphs/` next to input CSV → Task 4 `_save` + Task 5 `main`. ✓
- Missing-file and empty-after-filter guards → Task 5 `main`. ✓
- Verify by running on real data → Task 5 Steps 3-4. ✓

**Placeholder scan:** No TBD/TODO; every code step shows complete code. ✓

**Type consistency:** `load_catalog` returns a DataFrame with `time` (datetime) and `mag`; `bucket_by_period` consumes that and returns a DataFrame with `count` and `energy` indexed by period; `plot_frequency`/`plot_energy` consume the buckets DataFrame; `plot_magnitude`/`plot_cumulative` consume the cleaned event DataFrame. Names consistent across tasks. ✓
