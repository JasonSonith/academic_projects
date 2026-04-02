# Earthquake Prediction — Seismic Data Pipeline

## Project Overview
Python 3.12.3 seismic data analysis pipeline for earthquake prediction using the NLPSA (Nonlinear Phase Space Algorithm). Downloads broadband seismic waveforms from IRIS FDSN, labels phases (noise/P-wave/S-wave/coda), and preprocesses data for ML models.

**Key libraries:** ObsPy, PyTorch (CUDA 12), Pandas, NumPy, SciPy, Matplotlib

## Environment Setup
```bash
# Activate virtual environment (from project root)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Python 3.12.3, CUDA 12.x (via PyTorch 2.10)
```

## Directory Structure
```
src/                  # Main source code (all Python scripts go here)
scripts/              # Utility scripts (fill_datainfo.py)
csv/                  # Generated data — GITIGNORED, never commit
  raw_files/          #   Raw fetched CSVs
  fdsn_files/         #   FDSN event directories
  channels/           #   Channel-split and processed CSVs
mseed_data/           # Raw miniSEED files from IRIS
raw_data/             # External reference data
txt/                  # Text output files
literature/           # Research papers and references
directory_config/     # File management utilities
nlpsa_results/        # Results after processing data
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
- **Stage 1** `parse_channels()` — Split raw CSVs by channel (HHE/HHN/HHZ or HH1/HH2/HHZ)
- **Stage 2** `merge_channels()` — Merge channels into single rows, compute `power_val`
- **Stage 3** — Normalize and prepare for NLPSA

### 3. Cleanup invalid events (`src/cleanup_event_dirs.py`)
```bash
python src/cleanup_event_dirs.py            # dry-run
python src/cleanup_event_dirs.py --delete   # actually delete
```
Removes event dirs that are metadata-only or have < 360,000 noise rows per channel.

### 4. Fill data info (`scripts/fill_datainfo.py`)
Generates `csv/datainfo.xlsx` with statistics (power_val range, record counts, channel completeness).

## Data Pipeline Flow
```
IRIS FDSN → raw CSVs (per event, per channel)
  → parse_channels (split by channel)
  → merge_channels (combine HH1+HH2+HHZ into rows, add power_val)
  → normalize → NLPSA phase space analysis
```

## Gotchas & Important Notes
- **Data sizes:** Each channel CSV can be 50-80 MB; full datasets are multi-GB. Never commit `csv/`.
- **IRIS rate limits:** FDSN requests may be throttled. Use reasonable date ranges and `--max-events` to limit.
- **360K noise rows:** Cleanup script requires 360,000 noise rows per channel (60 min x 60 sec x 100 sps). Events below this threshold are invalid.
- **Channel naming:** Some stations use HHE/HHN/HHZ, others use HH1/HH2/HHZ. The `CHANNELS` list in `Preprocess` handles both: `['HHN', 'HHZ', 'HHE', 'HH1', 'HH2']`.
- **WSL2:** Project runs on WSL2. Watch for file locking issues on Windows-mounted paths (`/mnt/c/`).
- **No test suite:** There is currently no automated test suite.

## Obsidian Vault — Research Notes
The user's Obsidian vault has a `Research/` folder with project-relevant notes accessible via the Obsidian MCP tools:
- `Research/Mseed guide.md` — miniSEED format reference
- `Research/Ranking Earthquake Prediction Algorithms - Paper Notes.md` — paper notes on prediction algorithm comparisons
- `Research/Which Picker Fits My Data - Paper Notes.md` — paper notes on phase picker selection
- `Research/NLPSA code/TrainEQPhasespaceTextWithDM_HHE - Code Walkthrough.md` — walkthrough of the NLPSA training code
- `Research/libraries/` — reference notes on NumPy, ObsPy, and Pandas
- `Research/NLPSA In Depth` — reference on how the NLPSA algorithm for predicting Earthquakes (where the preprocessed data goes) works
- `Research/NLPSA Results Analysis Workflow` - Workflow for excel files in nlpsa_results

Use these notes for context when the user references research, papers, or library usage.

## File Organization Rules
- Source code goes in `src/`
- Utility scripts go in `scripts/`
- Never commit `csv/`, `venv/`, `__pycache__/`, or `.pyc` files (covered by `.gitignore`)
- Keep generated data out of git — only code and configuration are tracked
