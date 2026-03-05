"""
Cleanup script for csv/fdsn_files/ event directories.

Deletes invalid event directories based on two criteria:
1. Metadata-only: directory contains no .csv files
2. Insufficient noise: total rows with phase == "noise" for any single channel < 360,000
   (= 60 min × 60 sec × 100 sps)

Usage:
    python src/cleanup_event_dirs.py               # dry-run (shows what would be deleted)
    python src/cleanup_event_dirs.py --delete      # actually delete directories
"""

import argparse
import shutil
from pathlib import Path
import pandas as pd

FDSN_DIR = Path("csv/fdsn_files")
CHANNELS = ["HH1", "HH2", "HHZ"]
MIN_NOISE_ROWS = 360_000  # 60 min × 60 sec × 100 sps


def count_noise_rows_per_channel(csv_files: list[Path]) -> dict[str, int]:
    """Return total noise rows per channel across all CSVs in a directory."""
    channel_noise: dict[str, int] = {ch: 0 for ch in CHANNELS}
    for csv_path in csv_files:
        # Identify channel from filename (e.g., IU.TATO.10.HH1_...)
        name = csv_path.name
        matched_channel = None
        for ch in CHANNELS:
            if f".{ch}_" in name or f"_{ch}_" in name or name.endswith(f".{ch}.csv"):
                matched_channel = ch
                break
        if matched_channel is None:
            continue
        try:
            df = pd.read_csv(csv_path, usecols=["phase"])
            noise_count = (df["phase"] == "noise").sum()
            channel_noise[matched_channel] += noise_count
        except Exception as e:
            print(f"  WARNING: could not read {csv_path.name}: {e}")
    return channel_noise


def check_directory(event_dir: Path) -> tuple[bool, str]:
    """
    Check if an event directory is valid.

    Returns:
        (should_delete, reason)
    """
    csv_files = list(event_dir.glob("*.csv"))

    # Criterion 1: metadata-only
    if not csv_files:
        return True, "metadata-only (no CSVs)"

    # Criterion 2: insufficient noise rows per channel
    channel_noise = count_noise_rows_per_channel(csv_files)
    channels_with_data = [ch for ch in CHANNELS if channel_noise[ch] > 0]

    if not channels_with_data:
        return True, "CSVs found but no recognized channel data"

    for ch in channels_with_data:
        if channel_noise[ch] < MIN_NOISE_ROWS:
            minutes = channel_noise[ch] / 100 / 60
            return True, (
                f"insufficient noise on {ch}: "
                f"{channel_noise[ch]:,} rows ({minutes:.1f} min) < {MIN_NOISE_ROWS:,} required"
            )

    return False, "valid"


def main():
    parser = argparse.ArgumentParser(description="Clean up invalid event directories")
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete directories (default: dry-run only)",
    )
    parser.add_argument(
        "--dir",
        default=str(FDSN_DIR),
        help=f"Directory to scan (default: {FDSN_DIR})",
    )
    args = parser.parse_args()

    scan_dir = Path(args.dir)
    if not scan_dir.exists():
        print(f"ERROR: directory not found: {scan_dir}")
        return

    mode = "DELETE" if args.delete else "DRY-RUN"
    print(f"=== Event Directory Cleanup ({mode}) ===")
    print(f"Scanning: {scan_dir.resolve()}")
    print(f"Min noise rows required: {MIN_NOISE_ROWS:,} (60 min @ 100 sps)\n")

    event_dirs = sorted(
        d for d in scan_dir.iterdir() if d.is_dir() and d.name.endswith("_event")
    )
    print(f"Found {len(event_dirs)} event directories\n")

    to_delete = []
    to_keep = []

    for event_dir in event_dirs:
        should_delete, reason = check_directory(event_dir)
        if should_delete:
            to_delete.append((event_dir, reason))
            print(f"  [DELETE] {event_dir.name}")
            print(f"           Reason: {reason}")
        else:
            to_keep.append(event_dir)
            print(f"  [KEEP]   {event_dir.name}")

    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  To delete: {len(to_delete)}")
    print(f"  To keep:   {len(to_keep)}")

    if not to_delete:
        print("\nNothing to delete.")
        return

    if not args.delete:
        print(f"\nDRY-RUN: No directories were deleted.")
        print(f"Run with --delete to actually remove them.")
    else:
        print(f"\nDeleting {len(to_delete)} directories...")
        failed = []
        for event_dir, reason in to_delete:
            try:
                shutil.rmtree(event_dir)
                print(f"  Deleted: {event_dir.name}")
            except Exception as e:
                print(f"  FAILED:  {event_dir.name} ({e})")
                failed.append(event_dir)
        print(f"\nDone. {len(to_keep)} valid event directories remain.")
        if failed:
            print(f"WARNING: {len(failed)} director(ies) could not be deleted (likely Windows file lock):")
            for d in failed:
                print(f"  {d.name}")
            print("Close any process holding those files (Windows Explorer, Defender) and re-run.")

    return to_keep


if __name__ == "__main__":
    main()
