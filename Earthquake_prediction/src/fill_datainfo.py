"""
Populate the FDSN sheet in csv/datainfo.xlsx with per-file metadata.
Reads each CSV from csv/channels/fdsn_3/ in chunks to avoid OOM.

Column schema (channel files): timestamp, HH1, HH2, HHZ, power_val, is_event
Network and station are extracted from the filename (e.g. IU.TATO_...).
"""

import glob
import math
import os

import openpyxl
import pandas as pd

FDSN_DIR = "csv/channels/fdsn_3"
XLSX_PATH = "csv/datainfo.xlsx"
FDSN_SHEET = "FDSN"
CHUNKSIZE = 100_000

HEADERS = ["File", "Network", "Station", "Min Val", "Max Val",
           "# of records", "Event Start Time", "Event End time"]


def process_file(filepath: str) -> dict:
    filename = os.path.basename(filepath)
    is_event = "_event" in filename and "_non_event" not in filename

    # Extract network and station from filename prefix: IU.TATO_...
    prefix = filename.split("_")[0]   # "IU.TATO"
    parts = prefix.split(".")
    network = parts[0] if len(parts) >= 1 else ""
    station = parts[1] if len(parts) >= 2 else ""

    min_val = math.inf
    max_val = -math.inf
    record_count = 0
    first_event_time = None
    last_event_time = None

    for chunk in pd.read_csv(filepath, chunksize=CHUNKSIZE, low_memory=False):
        record_count += len(chunk)

        if "power_val" in chunk.columns:
            chunk_min = chunk["power_val"].min()
            chunk_max = chunk["power_val"].max()
            if chunk_min < min_val:
                min_val = chunk_min
            if chunk_max > max_val:
                max_val = chunk_max

        if is_event and "is_event" in chunk.columns and "timestamp" in chunk.columns:
            event_rows = chunk[chunk["is_event"] == 1]
            if not event_rows.empty:
                if first_event_time is None:
                    first_event_time = event_rows.iloc[0]["timestamp"]
                last_event_time = event_rows.iloc[-1]["timestamp"]

    return {
        "File": filename,
        "Network": network,
        "Station": station,
        "Min Val": round(min_val, 6) if min_val != math.inf else "",
        "Max Val": round(max_val, 6) if max_val != -math.inf else "",
        "# of records": record_count,
        "Event Start Time": first_event_time if is_event else "",
        "Event End time": last_event_time if is_event else "",
    }


def get_or_create_workbook() -> openpyxl.Workbook:
    if os.path.exists(XLSX_PATH):
        wb = openpyxl.load_workbook(XLSX_PATH)
    else:
        wb = openpyxl.Workbook()
        wb.remove(wb.active)

    if FDSN_SHEET not in wb.sheetnames:
        ws = wb.create_sheet(FDSN_SHEET)
        for col, header in enumerate(HEADERS, start=1):
            ws.cell(row=1, column=col, value=header)

    return wb


def main():
    csv_files = sorted(glob.glob(os.path.join(FDSN_DIR, "*.csv")))
    print(f"Found {len(csv_files)} CSV files in {FDSN_DIR}\n")

    if not csv_files:
        print("Nothing to process.")
        return

    rows = []
    for filepath in csv_files:
        filename = os.path.basename(filepath)
        print(f"Processing {filename} ...", flush=True)
        row = process_file(filepath)
        rows.append(row)
        print(f"  records={row['# of records']:,}  "
              f"power=[{row['Min Val']}, {row['Max Val']}]  "
              f"net={row['Network']!r}  sta={row['Station']!r}  "
              f"event_start={row['Event Start Time'] or '—'}")

    wb = get_or_create_workbook()
    ws = wb[FDSN_SHEET]

    # Find header columns (works whether sheet was just created or pre-existing)
    col_map = {}
    for cell in ws[1]:
        if cell.value in HEADERS:
            col_map[cell.value] = cell.column

    missing = [h for h in HEADERS if h not in col_map]
    if missing:
        raise ValueError(f"Headers missing from sheet: {missing}")

    # Write rows starting after header
    for i, row in enumerate(rows):
        excel_row = 2 + i
        for header, col in col_map.items():
            ws.cell(row=excel_row, column=col, value=row[header])

    os.makedirs(os.path.dirname(XLSX_PATH), exist_ok=True)
    wb.save(XLSX_PATH)
    print(f"\nWrote {len(rows)} rows to '{FDSN_SHEET}' sheet → {XLSX_PATH}")


if __name__ == "__main__":
    main()
