# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Seismic data pipeline for earthquake detection using NLPSA (Nonlinear Phase Space Analysis). Downloads continuous earthquake waveforms from IRIS, labels samples with phase information (noise, P-wave, S-wave, post-event), and prepares normalized datasets for deep learning.

## Commands

```bash
# Download seismic data from IRIS (event + non-event)
python src/seismic_event_fetcher.py \
  --station GUAP6 --network NP \
  --start-date 2020-01-01 --end-date 2020-12-31 \
  --min-magnitude 4.5 --max-magnitude 7.0 \
  --max-distance 500 --pre-event-minutes 60

# Parse STEAD benchmark dataset
python src/raw_preprocess/stead_parser.py \
  --category earthquake_local --batch-size 100 --max-traces 1000

# Parse miniSEED files
python src/raw_preprocess/mseed_parser.py

# Run preprocessing pipeline (channel parsing → target extraction → normalization)
python src/preprocess.py

# Install dependencies
pip install -r requirements.txt
```

## Architecture

### Data Pipeline Flow

1. **Fetch** (`src/seismic_event_fetcher.py`) — Queries IRIS FDSN for station coordinates and earthquake catalog, downloads continuous waveforms, estimates P/S/coda arrival times via TauP ray tracing, labels each sample. When no earthquakes are found, downloads noise data with `_non_event` suffix instead.

2. **Raw Parse** (`src/raw_preprocess/`) — Converts binary formats to structured DataFrames:
   - `stead_parser.py`: Parses STEAD benchmark via seisbench with vectorized batch processing and resumable progress tracking
   - `mseed_parser.py`: Parses miniSEED format files via ObsPy

3. **Preprocess** (`src/preprocess.py`) — Three-stage orchestrator:
   - Stage 1: Channel parsing — takes raw files from `csv/raw_files/`, separates by channel, outputs to `csv/channels/fdsn/` with per-channel subdirectories (`HH1/`, `HH2/`, `HHZ/`)
   - Stage 2: Target extraction — takes channel files from `csv/channels/fdsn/{channel}/`, drops timestamps, outputs to `csv/target_NLPSA/fdsn_target_nlpsa/{channel}/`
   - Stage 3: Normalization — takes target files from `csv/target_NLPSA/fdsn_target_nlpsa/{channel}/`, min-max scales amplitudes to [-1, 1], converts labels to binary, outputs to `csv/normalized_NLPSA/fdsn_normalized_NLPSA/{channel}/`

### File Naming Convention

Output files use `_event` / `_non_event` suffixes to distinguish earthquake data from noise:
- Event: `{channel_id}_{timestamp}_event.csv` in `{timestamp}_{magnitude}_event/` directories
- Non-event: `{channel_id}_{timestamp}_non_event.csv` in `{timestamp}_non_event/` directories
- Metadata: `metadata_{timestamp}_event.json` or `metadata_{timestamp}_non_event.json`

### CSV Column Schema (fetched data)

`timestamp`, `amplitude`, `is_event` (0/1), `phase` (noise/p_wave/s_wave/post_event), `network`, `station`, `location`, `channel`, `sampling_rate`, `event_magnitude`, `event_distance_km`, `origin_time`, `p_arrival_time`, `s_arrival_time`

### Key Data Directories

- `csv/raw_files/` — Fetcher output (event + non-event CSVs)
- `csv/channels/fdsn/{HH1,HH2,HHZ}/` — Channel-parsed data
- `csv/target_NLPSA/fdsn_target_nlpsa/{HH1,HH2,HHZ}/` — Prepared for NLPSA (timestamps dropped)
- `csv/normalized_NLPSA/fdsn_normalized_NLPSA/{HH1,HH2,HHZ}/` — Final normalized datasets
- `csv/stead_files/` — STEAD dataset exports

## Key Dependencies

- **ObsPy** (`obspy`): FDSN data access, TauP ray tracing (IASP91 model), miniSEED I/O
- **seisbench**: STEAD benchmark dataset access
- **PyTorch** with CUDA 12: Model training (GPU-accelerated)
- **pandas/numpy**: Data manipulation throughout the pipeline
