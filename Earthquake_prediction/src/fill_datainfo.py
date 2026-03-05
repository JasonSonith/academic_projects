"""
Populate the STEAD and FDSN sheets in csv/datainfo.xlsx with per-file metadata.
Reads each CSV in chunks to avoid OOM on large files.
"""

import glob
import os
import math

import pandas as pd
import openpyxl

STEAD_DIR = "csv/stead_files"
XLSX_PATH = "csv/datainfo.xlsx"
SHEET_NAME = "STEAD"
CHUNKSIZE = 100_000

FDSN_DIR = "csv/fdsn_files/processed"
FDSN_SHEET = "FDSN"
FDSN_HEADER_ROW = 1

HEADERS = ["File", "Network", "Station", "Min Val", "Max Val",
           "# of records", "Event Start Time", "Event End time"]


def process_file(filepath: str) -> dict:
    filename = os.path.basename(filepath)
    is_event = "_event" in filename and "_non_event" not in filename

    min_amp = math.inf
    max_amp = -math.inf
    record_count = 0
    networks: set[str] = set()
    stations: set[str] = set()
    first_p_wave_time = None
    first_post_event_time = None

    for chunk in pd.read_csv(filepath, chunksize=CHUNKSIZE, low_memory=False):
        record_count += len(chunk)

        chunk_min = chunk["amplitude"].min()
        chunk_max = chunk["amplitude"].max()
        if chunk_min < min_amp:
            min_amp = chunk_min
        if chunk_max > max_amp:
            max_amp = chunk_max

        nets = chunk["network"].dropna().astype(str).unique()
        stations_chunk = chunk["station"].dropna().astype(str).unique()
        networks.update(nets)
        stations.update(stations_chunk)

        if is_event and first_p_wave_time is None:
            p_rows = chunk[chunk["phase"] == "p_wave"]
            if not p_rows.empty:
                first_p_wave_time = p_rows.iloc[0]["timestamp"]

        if is_event and first_post_event_time is None:
            pe_rows = chunk[chunk["phase"] == "post_event"]
            if not pe_rows.empty:
                first_post_event_time = pe_rows.iloc[0]["timestamp"]

    return {
        "File": filename,
        "Network": ", ".join(sorted(networks)),
        "Station": ", ".join(sorted(stations)),
        "Min Val": round(min_amp, 6),
        "Max Val": round(max_amp, 6),
        "# of records": record_count,
        "Event Start Time": first_p_wave_time if is_event else "",
        "Event End time": first_post_event_time if is_event else "",
    }


def find_header_columns(ws, header_row: int) -> dict[str, int]:
    col_map = {}
    for cell in ws[header_row]:
        if cell.value in HEADERS:
            col_map[cell.value] = cell.column
    return col_map


def process_fdsn(wb):
    csv_files = sorted(glob.glob(os.path.join(FDSN_DIR, "*", "*.csv")))
    print(f"\nFound {len(csv_files)} FDSN CSV files to process.\n")

    rows = []
    for filepath in csv_files:
        filename = os.path.basename(filepath)
        print(f"Processing {filename} ...", flush=True)
        row = process_file(filepath)
        rows.append(row)
        print(f"  records={row['# of records']:,}  amp=[{row['Min Val']}, {row['Max Val']}]"
              f"  net={row['Network']!r}  p_wave={row['Event Start Time'] or '—'}")

    ws = wb[FDSN_SHEET]
    col_map = find_header_columns(ws, header_row=FDSN_HEADER_ROW)
    missing = [h for h in HEADERS if h not in col_map]
    if missing:
        raise ValueError(f"Headers not found in row {FDSN_HEADER_ROW}: {missing}")

    for i, row in enumerate(rows):
        excel_row = FDSN_HEADER_ROW + 1 + i
        for header, col in col_map.items():
            ws.cell(row=excel_row, column=col, value=row[header])

    print(f"\nWrote {len(rows)} rows to '{FDSN_SHEET}' sheet in {XLSX_PATH}")


def main():
    csv_files = sorted(glob.glob(os.path.join(STEAD_DIR, "*.csv")))
    print(f"Found {len(csv_files)} CSV files to process.\n")

    rows = []
    for filepath in csv_files:
        filename = os.path.basename(filepath)
        print(f"Processing {filename} ...", flush=True)
        row = process_file(filepath)
        rows.append(row)
        print(f"  records={row['# of records']:,}  amp=[{row['Min Val']}, {row['Max Val']}]"
              f"  net={row['Network']!r}  p_wave={row['Event Start Time'] or '—'}")

    wb = openpyxl.load_workbook(XLSX_PATH)
    ws = wb[SHEET_NAME]

    col_map = find_header_columns(ws, header_row=4)
    missing = [h for h in HEADERS if h not in col_map]
    if missing:
        raise ValueError(f"Headers not found in row 4: {missing}")

    for i, row in enumerate(rows):
        excel_row = 5 + i
        for header, col in col_map.items():
            ws.cell(row=excel_row, column=col, value=row[header])

    print(f"\nWrote {len(rows)} rows to '{SHEET_NAME}' sheet in {XLSX_PATH}")

    process_fdsn(wb)

    wb.save(XLSX_PATH)
    print(f"\nSaved {XLSX_PATH}")


if __name__ == "__main__":
    main()
