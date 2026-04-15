import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.utils.dataframe import dataframe_to_rows

NLPSA_RESULTS_DIR = Path(__file__).resolve().parent.parent / "nlpsa_results"


def find_training_summary(log_dir):
    csvs = list(log_dir.glob("*.training.summary.csv"))
    if not csvs:
        raise FileNotFoundError(f"No training summary CSV found in {log_dir}")
    return csvs[0]


def sort_sheet_in_place(ws, col_idx, ascending=True):
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    rows.sort(key=lambda r: (r[col_idx - 1] is None, r[col_idx - 1]), reverse=not ascending)
    for row_idx, row in enumerate(rows, start=2):
        for c, val in enumerate(row, start=1):
            ws.cell(row=row_idx, column=c, value=val)


def process_training_summary(summary_csv):
    df = pd.read_csv(summary_csv)
    xlsx_path = summary_csv.with_suffix(".xlsx")

    if xlsx_path.exists():
        wb = load_workbook(xlsx_path)
        main_ws = wb.worksheets[0]
    else:
        wb = Workbook()
        main_ws = wb.active
        main_ws.title = summary_csv.stem[:31]
        for r in dataframe_to_rows(df, index=False, header=True):
            main_ws.append(list(r))

    cols = [cell.value for cell in main_ws[1]]
    pd_col = cols.index("PD") + 1
    sort_sheet_in_place(main_ws, pd_col, ascending=True)

    try:
        wb.save(xlsx_path)
        print(f"Training summary sorted and saved: {xlsx_path}")
    except PermissionError:
        alt_path = xlsx_path.with_stem(xlsx_path.stem + "_analyzed")
        wb.save(alt_path)
        print(f"Original file locked. Saved to: {alt_path}")

    return df


def best_params(df, n=5):
    return df.sort_values(["PD", "SOAT", "NOTIFYTIME"], ascending=[True, True, False]).head(n)


def save_best_params(best, log_dir, dir_name):
    out_path = log_dir / "best_params.txt"
    lines = [f"Best {len(best)} parameters — {dir_name}\n", "=" * 60 + "\n\n"]
    for rank, (_, row) in enumerate(best.iterrows(), start=1):
        lines.append(f"#{rank}  {row['param']}\n")
        lines.append(f"    PD={row['PD']:.4f}  SOAT={int(row['SOAT'])}  NOTIFYTIME={int(row['NOTIFYTIME'])}\n")
        lines.append(f"    B={int(row['B'])} N={int(row['N'])} W={int(row['W'])} S={int(row['S'])} "
                     f"D={int(row['D'])} L={int(row['L'])} M={int(row['M'])} g={row['g']}\n\n")
    out_path.write_text("".join(lines))
    print(f"Best params saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="NLPSA Results Analysis Workflow")
    parser.add_argument("--dir", required=True, help="Results subfolder under nlpsa_results/ (e.g. Mseed_Power_val)")
    args = parser.parse_args()

    base_dir = NLPSA_RESULTS_DIR / args.dir
    log_dir = base_dir / "log"

    if not base_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {base_dir}")

    summary_csv = find_training_summary(log_dir)
    print(f"Processing: {summary_csv.name}")
    df = process_training_summary(summary_csv)

    best = best_params(df)
    save_best_params(best, log_dir, args.dir)

    print("\nTop 5 parameters:")
    for rank, (_, row) in enumerate(best.iterrows(), start=1):
        print(f"  #{rank} {row['param']}  PD={row['PD']:.4f}  SOAT={int(row['SOAT'])}  NOTIFYTIME={int(row['NOTIFYTIME'])}")


if __name__ == "__main__":
    main()
