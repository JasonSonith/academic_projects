import argparse
from datetime import datetime
import json
import numpy as np
import pandas as pd
from pathlib import Path
import seisbench.data as sbd
from tqdm import tqdm

#for category noise for non events and 'earthquake_local' for events
def parse_sample_value(val):
    """Parse sample index values, handling None and string formats."""
    if val is None or val == '':
        return None

    if isinstance(val, str):
        val = val.strip('[]')

    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def generate_trace_rows_vectorized(waveform, meta, category):
    """Vectorized version of trace row generation - 50-100x faster."""
    sampling_rate = 100.0
    n_samples = waveform.shape[1]
    channels = ['E', 'N', 'Z']
    receiver_type = meta.get('receiver_type', 'HH') or 'HH'

    p_arrival = parse_sample_value(meta.get('trace_p_arrival_sample'))
    s_arrival = parse_sample_value(meta.get('trace_s_arrival_sample'))
    coda_end = parse_sample_value(meta.get('trace_coda_end_sample'))

    start_time_str = meta.get('trace_start_time')
    start_time = pd.to_datetime(start_time_str) if start_time_str else pd.Timestamp('1970-01-01')

    # Vectorized timestamps for all samples
    time_offsets = pd.to_timedelta(np.arange(n_samples) / sampling_rate, unit='s')
    timestamps = start_time + time_offsets
    timestamp_strs = timestamps.strftime('%Y-%m-%dT%H:%M:%S.%f').str[:-3] + 'Z'

    # Vectorized is_earthquake
    sample_indices = np.arange(n_samples)
    if category == 'noise' or p_arrival is None:
        is_earthquake = np.zeros(n_samples, dtype=bool)
    else:
        if coda_end is None:
            is_earthquake = sample_indices >= p_arrival
        else:
            is_earthquake = (sample_indices >= p_arrival) & (sample_indices <= coda_end)

    # Vectorized phase classification
    phase = np.full(n_samples, 'noise', dtype=object)
    if category != 'noise' and p_arrival is not None:
        phase[sample_indices < p_arrival] = 'pre_event'
        if s_arrival:
            phase[(sample_indices >= p_arrival) & (sample_indices < s_arrival)] = 'p_wave'
            if coda_end:
                phase[(sample_indices >= s_arrival) & (sample_indices <= coda_end)] = 's_wave_coda'
                phase[sample_indices > coda_end] = 'post_event'
            else:
                phase[sample_indices >= s_arrival] = 's_wave_coda'
        elif coda_end:
            phase[(sample_indices >= p_arrival) & (sample_indices <= coda_end)] = 'p_wave'
            phase[sample_indices > coda_end] = 'post_event'
        else:
            phase[sample_indices >= p_arrival] = 'p_wave'

    # Static metadata values
    network = meta.get('station_network_code', '')
    station = meta.get('station_code', '')
    location = meta.get('station_location_code', '00') or '00'
    start_time_iso = start_time.isoformat()
    magnitude = meta.get('source_magnitude')
    source_distance_km = meta.get('source_distance_km')
    trace_name = meta.get('trace_name')

    # Build DataFrame for all channels at once
    dfs = []
    for ch_idx, channel in enumerate(channels):
        channel_code = f"{receiver_type}{channel}"
        df = pd.DataFrame({
            'timestamp': timestamp_strs,
            'amplitude': waveform[ch_idx].astype(int),
            'network': network,
            'station': station,
            'location': location,
            'channel': channel_code,
            'sampling_rate': sampling_rate,
            'start_time': start_time_iso,
            'is_earthquake': is_earthquake,
            'phase': phase,
            'p_arrival': p_arrival,
            's_arrival': s_arrival,
            'coda_end': coda_end,
            'magnitude': magnitude,
            'source_distance_km': source_distance_km,
            'trace_name': trace_name,
        })
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


# Column order for consistent CSV output
COLUMN_ORDER = [
    'timestamp', 'amplitude', 'network', 'station', 'location', 'channel',
    'sampling_rate', 'start_time', 'is_earthquake', 'phase',
    'p_arrival', 's_arrival', 'coda_end', 'magnitude', 'source_distance_km', 'trace_name',
    'num_records'
]


def load_progress(progress_file):
    """Load progress from JSON file, returns last completed batch index or -1."""
    if progress_file.exists():
        with open(progress_file, 'r') as f:
            progress = json.load(f)
        return progress.get('last_completed_batch', -1)
    return -1


def save_progress(progress_file, batch_num, category, total_batches):
    """Save progress to JSON file."""
    progress = {
        'category': category,
        'last_completed_batch': batch_num,
        'total_batches': total_batches,
        'last_updated': datetime.now().isoformat()
    }
    with open(progress_file, 'w') as f:
        json.dump(progress, f, indent=2)


def process_batch(stead, filtered_indices, batch_start, batch_size, category, output_file):
    """Process a single batch of traces and write to CSV.

    Uses vectorized operations and pandas for fast processing.
    """
    batch_end = min(batch_start + batch_size, len(filtered_indices))
    dfs = []

    # Collect all DataFrames for this batch
    for trace_idx in range(batch_start, batch_end):
        i = filtered_indices[trace_idx]
        waveform, meta = stead.get_sample(i)

        df = generate_trace_rows_vectorized(waveform, meta, category)
        dfs.append(df)

        # Help garbage collector by deleting large objects
        del waveform, meta

    # Concatenate all DataFrames and add num_records
    result_df = pd.concat(dfs, ignore_index=True)
    result_df['num_records'] = len(result_df)

    # Write to CSV using pandas (faster than csv.DictWriter)
    result_df[COLUMN_ORDER].to_csv(output_file, index=False)

    return len(result_df)


def export_to_csv_batched(output_path, category, batch_size=100, max_traces=1000, resume=True):
    """Export STEAD data to CSV files in batches.

    Args:
        output_path: Directory to write batch files
        category: 'earthquake_local' or 'noise'
        batch_size: Number of traces per batch file
        max_traces: Maximum number of traces to process (None for all)
        resume: Whether to resume from progress file
    """
    print(f"Loading STEAD dataset...")
    stead = sbd.STEAD(force = True)
    df_meta = stead.metadata

    # Get indices for this category
    if category == 'noise':
        filtered_indices = df_meta[df_meta['trace_category'] == 'noise'].index.tolist()
    else:
        filtered_indices = df_meta[df_meta['trace_category'] == 'earthquake_local'].index.tolist()

    # Limit traces if specified
    total_available = len(filtered_indices)
    if max_traces is not None:
        filtered_indices = filtered_indices[:max_traces]

    total_traces = len(filtered_indices)
    total_batches = (total_traces + batch_size - 1) // batch_size  # Ceiling division

    print(f"Category: {category}")
    print(f"Available traces: {total_available:,}")
    print(f"Processing traces: {total_traces:,}")
    print(f"Batch size: {batch_size}")
    print(f"Total batches: {total_batches}")

    # Setup output directory
    parts_dir = output_path / 'parts'
    parts_dir.mkdir(parents=True, exist_ok=True)
    progress_file = output_path / 'progress.json'

    # Check for resume
    start_batch = 0
    if resume:
        last_completed = load_progress(progress_file)
        if last_completed >= 0:
            start_batch = last_completed + 1
            print(f"Resuming from batch {start_batch} (batches 0-{last_completed} already complete)")

    if start_batch >= total_batches:
        print("All batches already complete!")
        return

    # Process batches with progress bar
    total_rows = 0
    for batch_num in tqdm(range(start_batch, total_batches), desc=f"Processing {category}", initial=start_batch, total=total_batches):
        batch_start = batch_num * batch_size
        output_file = parts_dir / f"part_{batch_num:04d}.csv"

        rows = process_batch(stead, filtered_indices, batch_start, batch_size, category, output_file)
        total_rows += rows

        # Save progress after each batch
        save_progress(progress_file, batch_num, category, total_batches)

    print(f"\nCompleted {category}: {total_traces:,} traces, {total_rows:,} rows across {total_batches} batch files")


def main():
    parser = argparse.ArgumentParser(description='Parse STEAD benchmark dataset to CSV')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Number of traces per batch file (default: 100)')
    parser.add_argument('--category', choices=['earthquake_local', 'noise', 'both'], default='both',
                        help='Category to process (default: both)')
    parser.add_argument('--max-traces', type=int, default=1000,
                        help='Maximum traces per category (default: 1000, use -1 for all)')
    parser.add_argument('--no-resume', action='store_true',
                        help='Start fresh, ignore existing progress')
    parser.add_argument('--output-dir', type=Path, default=Path('../csv/stead_files'),
                        help='Output directory (default: ../csv/stead_files)')

    args = parser.parse_args()

    max_traces = None if args.max_traces == -1 else args.max_traces
    resume = not args.no_resume

    # Process categories
    if args.category in ['earthquake_local', 'both']:
        event_path = args.output_dir / 'event'
        event_path.mkdir(parents=True, exist_ok=True)
        export_to_csv_batched(event_path, 'earthquake_local', args.batch_size, max_traces, resume)

    if args.category in ['noise', 'both']:
        non_event_path = args.output_dir / 'non_event'
        non_event_path.mkdir(parents=True, exist_ok=True)
        export_to_csv_batched(non_event_path, 'noise', args.batch_size, max_traces, resume)

    print("\nDone!")


if __name__ == '__main__':
    main()
