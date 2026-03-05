# Seismic Pipeline Orchestrator Memory

## Directory Structure
- Fetcher output goes to `--output-dir` directly (event/non_event subdirs created inside)
- `preprocess.py` reads from `csv/fdsn_files/unprocessed/` (hardcoded in main())
- Always pass `--output-dir csv/fdsn_files/unprocessed/` to the fetcher
- After preprocessing, move dirs from `unprocessed/` to `csv/fdsn_files/processed/`

## IU.TATO Station Data Availability (IRIS)
- HH1/HH2/HHZ channels active from 2009-09-22 onward (location code: '10')
- IRIS does NOT store continuous data for IU.TATO — only event-triggered windows
- 2019 data: completely unavailable (HTTP 204) despite metadata indicating active channels
- 2023 continuous noise: unavailable; BUT 2023 event-triggered waveforms ARE available (5 events found)
- 2017 available days (at 12:00:00 UTC): see patterns.md for full list
- 2018 available days: 2018-02-07, 2018-03-15, 2018-09-21, 2018-09-24, 2018-12-11, 2018-12-26
- Always probe availability before batching many fetch calls; use 12:00:00 UTC start time
- Some windows return partial data (gaps merged/interpolated): fewer than 360,000 rows expected

## Fetcher Parameter Notes
- `--start-date` is used both as the earthquake search window start AND as noise window start
- `--end-date` bounds the earthquake catalog search only (not the noise download)
- Use 1-day windows (`--end-date` = next calendar day) to limit earthquake search to that day
- NEVER use a far-future end date — it will find all earthquakes from start to that date
- Non-event: fetcher calls `process_non_event(start_date, output_path, pre_event_minutes)`
  - `pre_event_minutes` is reused as `duration_minutes` for noise windows
- Event: fetcher downloads from P-arrival minus pre_event_minutes to coda_end plus post_event_minutes

## Preprocessing Pipeline (preprocess.py)
- Stage 1 (parse_channels): reads rglob('*.csv') from unprocessed/, pivots by channel
  - Each single-channel raw CSV produces one wide-format file per (network, station) group
  - Output: `csv/channels/fdsn/` flat files + channel subdirs (HH1/, HH2/, HHZ/)
- Stage 1b (reorganize_by_channel): moves flat files matching channel pattern into subdirs
- Stage 2 (extract_targets): drops timestamp column, outputs to `csv/target_NLPSA/fdsn_target_nlpsa/`
- Stage 3 (normalize): min-max scales to [-1,1], binary label conversion, to `csv/normalized_NLPSA/fdsn_normalized_NLPSA/`
- Each channel subdirectory in the preprocessed output mirrors the structure of the input

## Known Quirks
- parse_channels logs "X not found in file" for channels not present in a single-channel file — this is normal, not an error
- Non-event CSVs with gaps (partial rows) still process correctly through preprocess.py
- preprocess.py normalize() calls shutil.rmtree on the output dir before writing — existing normalized files are deleted each run
- See patterns.md for available IRIS data dates
