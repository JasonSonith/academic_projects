# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a seismic data processing tool that parses MinSEED (`.mseed`) earthquake sensor recordings and converts them to CSV format for analysis with the Phasespace algorithm.

## Commands

```bash
# Install dependencies (use venv)
pip install -r requirements.txt

# Run the parser with default input directory (mseed_data/)
python mseed_parser.py

# Run with custom input directory
python mseed_parser.py -p /path/to/mseed/files
python mseed_parser.py --path /path/to/mseed/files
```

## Architecture

**Data Flow:**
```
mseed_data/*.mseed → ObsPy Reader → CSV output (csv/)
```

**Key Components:**
- `mseed_parser.py` - Main script that reads MinSEED files using ObsPy, extracts waveform data and metadata (sampling rate, timestamps), and outputs CSV files with `timestamp` and `amplitude` columns
- `mseed_data/` - Input directory containing raw `.mseed` seismic recordings
- `csv/` and `txt/` - Output directories (created automatically)

## Dependencies

The project uses ObsPy (installed from git) as the primary library for seismic data processing. ObsPy handles the MinSEED binary format standard used in seismology.

Key packages: obspy, numpy, scipy, matplotlib, pandas
