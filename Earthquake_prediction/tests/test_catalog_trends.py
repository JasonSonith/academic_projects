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
