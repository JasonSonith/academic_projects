import pytest
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from seismic_event_fetcher import log_run_history


# --- log_run_history tests ---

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


# --- fetch_non_events tests ---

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
