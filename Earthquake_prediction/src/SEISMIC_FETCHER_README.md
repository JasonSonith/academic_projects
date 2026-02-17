# Seismic Event Fetcher - User Guide

## Overview

The Seismic Event Fetcher downloads continuous seismic waveform data around earthquake events and labels each sample with phase information (noise, P-wave, S-wave, post-event). This creates labeled datasets perfect for the NLPSA (Nonlinear Phase Space Analysis) algorithm to detect topological anomalies in phase space attractors.

## Why This Tool?

Traditional seismic data often comes pre-segmented (just the earthquake portion). For phase space analysis, you need:

1. **Long noise baseline** - For the algorithm to build a stable phase space attractor
2. **Smooth transition** - Real noise transitioning into a real earthquake
3. **Sample-level labels** - Every data point tagged with its phase
4. **Rich metadata** - Network, station, channel, timing, event info

This tool provides all of that in one automated workflow.

## Installation

All required packages are already in your `requirements.txt`. The key dependency is ObsPy:

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Command

```bash
python src/seismic_event_fetcher.py \
  --station GUAP6 \
  --network NP \
  --start-date 2020-01-01 \
  --end-date 2020-12-31 \
  --min-magnitude 4.0 \
  --max-magnitude 7.0 \
  --max-distance 500
```

This will:
1. Find station GUAP6 coordinates from IRIS
2. Search for magnitude 4-7 earthquakes within 500 km
3. Download 1 hour of data before each P-wave + post-event buffer
4. Label every sample with phase information
5. Save to CSV files in `seismic_events/` directory

## Command Line Arguments

### Required Arguments

- `--station`: Station code (e.g., `GUAP6`, `PCRZ`, `ANMO`)
- `--start-date`: Start date in YYYY-MM-DD format
- `--end-date`: End date in YYYY-MM-DD format

### Optional Arguments

**Station Parameters:**
- `--network`: Network code (default: `*` for any)
- `--location`: Location code (default: `*` for any)
- `--channel`: Channel code (default: `HH*` for all broadband high-gain)

**Search Parameters:**
- `--min-magnitude`: Minimum earthquake magnitude (default: 4.0)
- `--max-magnitude`: Maximum earthquake magnitude (default: 7.0)
- `--max-distance`: Maximum distance from station in km (default: 500)

**Data Window Parameters:**
- `--pre-event-minutes`: Minutes before P-wave arrival (default: 60)
- `--post-event-minutes`: Minutes after coda end (default: 10)

**Output Parameters:**
- `--output-dir`: Output directory (default: `seismic_events`)
- `--max-events`: Maximum events to process (default: None for all)

**Data Source:**
- `--data-center`: FDSN data center (default: `IRIS`, options: `USGS`, `NCEDC`, etc.)

## Output Format

### Directory Structure

```
seismic_events/
├── event_us6000abcd/
│   ├── NP.GUAP6.00.HHE_us6000abcd.csv
│   ├── NP.GUAP6.00.HHN_us6000abcd.csv
│   ├── NP.GUAP6.00.HHZ_us6000abcd.csv
│   └── metadata_us6000abcd.json
├── event_us7000efgh/
│   ├── NP.GUAP6.00.HHE_us7000efgh.csv
│   ├── NP.GUAP6.00.HHN_us7000efgh.csv
│   ├── NP.GUAP6.00.HHZ_us7000efgh.csv
│   └── metadata_us7000efgh.json
└── ...
```

Each event gets its own directory with:
- **One CSV per channel** (typically HHE, HHN, HHZ)
- **One metadata JSON file** with event and station info

### CSV File Format

Each CSV contains ~390,000 rows (for 60 minutes at 100 Hz sampling) with these columns:

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | UTCDateTime | Absolute timestamp for each sample |
| `amplitude` | float | Waveform amplitude (ground velocity, typically) |
| `is_event` | int | 0 = noise, 1 = earthquake (P/S/post) |
| `phase` | string | 'noise', 'p_wave', 's_wave', 'post_event' |
| `network` | string | Network code (e.g., 'NP') |
| `station` | string | Station code (e.g., 'GUAP6') |
| `location` | string | Location code (e.g., '00') |
| `channel` | string | Channel code (e.g., 'HHE') |
| `sampling_rate` | float | Samples per second (e.g., 100.0) |
| `event_id` | string | Unique event identifier |
| `event_magnitude` | float | Earthquake magnitude |
| `event_distance_km` | float | Distance from station to epicenter |
| `origin_time` | string | Earthquake origin time |
| `p_arrival_time` | string | P-wave arrival time at station |
| `s_arrival_time` | string | S-wave arrival time at station |

### Example CSV Data

```csv
timestamp,amplitude,is_event,phase,network,station,location,channel,sampling_rate,event_id,event_magnitude,event_distance_km,origin_time,p_arrival_time,s_arrival_time
2020-05-15T10:00:00.000000Z,123.45,0,noise,NP,GUAP6,00,HHE,100.0,us6000abcd,5.2,347.8,2020-05-15 11:03:27,2020-05-15 11:04:25,2020-05-15 11:05:42
2020-05-15T10:00:00.010000Z,124.12,0,noise,NP,GUAP6,00,HHE,100.0,us6000abcd,5.2,347.8,2020-05-15 11:03:27,2020-05-15 11:04:25,2020-05-15 11:05:42
...
2020-05-15T11:04:25.000000Z,1543.21,1,p_wave,NP,GUAP6,00,HHE,100.0,us6000abcd,5.2,347.8,2020-05-15 11:03:27,2020-05-15 11:04:25,2020-05-15 11:05:42
...
```

### Metadata JSON Format

```json
{
  "event": {
    "event_id": "us6000abcd",
    "origin_time": "2020-05-15T11:03:27.000000Z",
    "latitude": 10.5234,
    "longitude": -85.2341,
    "depth_km": 15.3,
    "magnitude": 5.2,
    "magnitude_type": "Mw",
    "distance_km": 347.8,
    "distance_deg": 3.13,
    "azimuth": 127.5,
    "back_azimuth": 307.5
  },
  "arrivals": {
    "p_wave": 58.3,
    "s_wave": 135.7,
    "coda_end": 2341.2
  },
  "station": {
    "network": "NP",
    "station": "GUAP6",
    "latitude": 8.7654,
    "longitude": -83.1234,
    "elevation": 345.0
  }
}
```

## Usage Examples

### Example 1: Testing (Fetch just a few events)

```bash
python src/seismic_event_fetcher.py \
  --station GUAP6 \
  --network NP \
  --start-date 2020-01-01 \
  --end-date 2020-01-31 \
  --min-magnitude 5.0 \
  --max-events 2 \
  --output-dir test_events
```

### Example 2: Large Regional Survey

```bash
python src/seismic_event_fetcher.py \
  --station GUAP6 \
  --network NP \
  --start-date 2019-01-01 \
  --end-date 2021-12-31 \
  --min-magnitude 4.0 \
  --max-magnitude 7.0 \
  --max-distance 800 \
  --output-dir regional_events
```

### Example 3: Large Earthquakes with Extended Windows

```bash
python src/seismic_event_fetcher.py \
  --station ANMO \
  --network IU \
  --start-date 2020-01-01 \
  --end-date 2020-12-31 \
  --min-magnitude 6.5 \
  --max-magnitude 8.0 \
  --max-distance 2000 \
  --pre-event-minutes 120 \
  --post-event-minutes 60 \
  --output-dir large_quakes
```

### Example 4: Specific Channel (Vertical only)

```bash
python src/seismic_event_fetcher.py \
  --station GUAP6 \
  --network NP \
  --channel HHZ \
  --start-date 2020-01-01 \
  --end-date 2020-12-31 \
  --min-magnitude 4.5 \
  --output-dir vertical_only
```

### Example 5: Using Python API

```python
from src.seismic_event_fetcher import SeismicEventFetcher

# Create fetcher
fetcher = SeismicEventFetcher(
    station='GUAP6',
    network='NP',
    channel='HH*'
)

# Get station info
lat, lon, elev = fetcher.get_station_coordinates()

# Search for earthquakes
events = fetcher.search_earthquakes(
    start_date='2020-01-01',
    end_date='2020-12-31',
    min_magnitude=4.0,
    max_magnitude=7.0,
    max_distance_km=500
)

# Process all events
from pathlib import Path
output_dir = Path('my_events')

for event in events:
    fetcher.process_event(
        event=event,
        output_dir=output_dir,
        pre_event_minutes=60,
        post_event_minutes=10
    )
```

## Converting to TXT Format for NLPSA

If your Java NLPSA code expects simple TXT files with just amplitude values:

```python
import pandas as pd

# Read CSV
df = pd.read_csv('seismic_events/event_us6000abcd/NP.GUAP6.00.HHE_us6000abcd.csv')

# Extract amplitude column
amplitudes = df['amplitude'].values

# Save to TXT (one value per line)
with open('output.txt', 'w') as f:
    for amp in amplitudes:
        f.write(f"{amp}\n")
```

Or use the existing `amplitude` column directly in your analysis.

## Phase Arrival Estimation

The script uses two methods to estimate when seismic phases arrive:

### 1. TauP Ray Tracing (Preferred)

Uses ObsPy's TauP library with the IASP91 Earth model to accurately calculate:
- P-wave arrival time
- S-wave arrival time
- Accounts for Earth's velocity structure, depth, and distance

### 2. Simple Velocity Model (Fallback)

If TauP fails, uses simple estimates:
- P-wave velocity: 6.0 km/s
- S-wave velocity: 3.5 km/s
- Travel time = distance / velocity

### Coda Duration

Estimated using empirical formula:
```
coda_duration = 10 * 10^(0.5 * magnitude) seconds
```

For a magnitude 5.0 earthquake:
- Coda ~ 316 seconds (5.3 minutes)

## Phase Labeling Logic

Each sample is labeled based on its timestamp relative to phase arrivals:

```
timestamp < P-arrival:        phase = 'noise',      is_event = 0
P-arrival ≤ timestamp < S:    phase = 'p_wave',     is_event = 1
S ≤ timestamp < coda_end:     phase = 's_wave',     is_event = 1
timestamp ≥ coda_end:         phase = 'post_event', is_event = 1
```

## Typical Data Sizes

For a typical event with 60 minutes pre-event + 10 minutes post-event:

- **Sampling rate**: 100 Hz
- **Duration**: ~70 minutes
- **Total samples**: ~420,000 per channel
- **Channels**: Usually 3 (HHE, HHN, HHZ)
- **CSV file size**: ~50-80 MB per channel
- **Total per event**: ~150-240 MB

For 10 events: ~1.5-2.4 GB

## Troubleshooting

### No data available

If you get "No data available for this time window":
- The station might not have been operating at that time
- Data might not be archived at the data center
- Try a different time range or station

### TauP failures

If you see "TauP failed" messages:
- The script automatically falls back to simple velocity model
- This is normal for some unusual source-receiver geometries

### Connection timeouts

If IRIS/USGS is slow:
- Try a different data center with `--data-center`
- Reduce the time window with `--pre-event-minutes`
- Process fewer events with `--max-events`

### Memory issues

For very long time windows:
- Reduce `--pre-event-minutes` and `--post-event-minutes`
- Process channels individually with `--channel HHE` (then HHN, HHZ)
- Process fewer events at a time

## Finding Station Codes

To find station codes:

1. **IRIS MetaData Aggregator**: https://ds.iris.edu/mda/
2. **ObsPy inventory**:
```python
from obspy.clients.fdsn import Client
client = Client("IRIS")
inventory = client.get_stations(
    network="NP",
    station="*",
    level="station"
)
print(inventory)
```

## Integration with NLPSA

Your NLPSA algorithm can now:

1. **Load the CSV data**
2. **Extract the amplitude column** for phase space reconstruction
3. **Use the phase labels** to evaluate detection accuracy:
   - Should detect when `is_event` changes from 0 to 1
   - Should identify the transition from `noise` to `p_wave`
4. **Leverage metadata** for analysis:
   - Event magnitude correlation
   - Distance effects
   - Station response characteristics

## Next Steps

After fetching data:

1. **Validate the labels** - Visualize a few events to verify phase boundaries
2. **Extract features** - Use the long noise baseline for attractor construction
3. **Train models** - Use labeled data for supervised or semi-supervised learning
4. **Evaluate** - Compare algorithm detections against ground truth labels

## Support

For issues with:
- **ObsPy/IRIS**: https://docs.obspy.org/
- **This script**: Check the error messages and verify station/date parameters
- **Data availability**: Use IRIS's web services to verify data exists

## License

This script uses ObsPy, which is licensed under LGPL. See ObsPy documentation for details.
