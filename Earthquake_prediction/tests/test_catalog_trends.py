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

import pytest
from catalog_trends import magnitude_to_energy

def test_magnitude_to_energy_scalar():
    # E = 10^(1.5*mag + 4.8); mag 4.0 -> 10^10.8
    assert magnitude_to_energy(4.0) == pytest.approx(10 ** 10.8)

def test_magnitude_to_energy_vectorized():
    out = magnitude_to_energy(pd.Series([4.0, 5.0]))
    assert out.iloc[0] == pytest.approx(10 ** 10.8)
    assert out.iloc[1] == pytest.approx(10 ** 12.3)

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
