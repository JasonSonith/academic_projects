# Earthquake Prediction — Seismic Data Pipeline

Python 3.12.3 seismic data analysis pipeline for earthquake prediction using the NLPSA (Nonlinear Phase Space Algorithm). Downloads broadband seismic waveforms from IRIS FDSN, labels phases (noise/P-wave/S-wave/coda), and preprocesses data for ML models.

## Environment Setup

```bash
source venv/bin/activate
pip install -r requirements.txt
```

## Key Scripts

### 1. Fetch seismic data (`src/seismic_event_fetcher.py`)

Downloads waveforms from IRIS FDSN with phase labels via TauP ray tracing.

```bash
python src/seismic_event_fetcher.py \
    --station TATO --network IU \
    --start-date 2019-01-01 --end-date 2019-12-31 \
    --min-magnitude 4.0 --max-magnitude 7.0 \
    --max-distance 500 --pre-event-minutes 60
```

Output: `csv/raw_files/unprocessed/` (one CSV per event per channel)

### 2. Preprocess data (`src/preprocess.py`)

Three-stage pipeline (class `Preprocess`, no CLI args — imported and called):

- **Stage 1** `parse_channels()` — Split raw CSVs by channel
- **Stage 2** `merge_channels()` — Merge channels into single rows, compute `power_val`
- **Stage 3** — Normalize and prepare for NLPSA

### 3. Post-process NLPSA results (`src/post_process.py`)

Sorts the training summary by PD (ascending) in place and identifies the top 5 best parameter sets.

```bash
python src/post_process.py --dir Mseed_Power_val
python src/post_process.py --dir fdsn-corrected
```

`--dir` is a subfolder name under `nlpsa_results/` (e.g. `fdsn-corrected`, `Mseed_Power_val`).

**Ranking logic:** lowest PD → lowest SOAT → highest NOTIFYTIME.

**Output:**
- `nlpsa_results/<dir>/log/<timestamp>.training.summary.xlsx` — main data sheet sorted by PD ascending (created from CSV if no xlsx exists)
- `nlpsa_results/<dir>/log/best_params.txt` — top 5 parameter sets with their PD, SOAT, NOTIFYTIME, and full parameter values

### 4. Cleanup invalid events (`src/cleanup_event_dirs.py`)

```bash
python src/cleanup_event_dirs.py            # dry-run
python src/cleanup_event_dirs.py --delete   # actually delete
```

Removes event dirs that are metadata-only or have fewer than 360,000 noise rows per channel.

### 5. Fill data info (`scripts/fill_datainfo.py`)

Generates `csv/datainfo.xlsx` with statistics (power_val range, record counts, channel completeness).

## Data Pipeline Flow

```
IRIS FDSN → raw CSVs (per event, per channel)
  → parse_channels (split by channel)
  → merge_channels (combine HH1+HH2+HHZ into rows, add power_val)
  → normalize → NLPSA phase space analysis
  → post_process (sort training summary by PD → best_params.txt)
```

## Results Folders

| Folder | Description |
|--------|-------------|
| `nlpsa_results/fdsn-corrected/` | FDSN broadband waveform results |
| `nlpsa_results/Mseed_Power_val/` | MiniSEED power_val results |
