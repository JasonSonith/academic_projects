import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from pathlib import Path


def load_catalog(path):
    """Read a USGS catalog CSV; return earthquakes-only, mag-present, time-sorted."""
    df = pd.read_csv(path)
    df['time'] = pd.to_datetime(df['time'], utc=True, format='ISO8601')
    df = df.dropna(subset=['mag'])
    df = df[df['type'] == 'earthquake']
    df = df.sort_values('time').reset_index(drop=True)
    return df


def magnitude_to_energy(mag):
    """Gutenberg-Richter energy in joules: E = 10^(1.5*mag + 4.8)."""
    return 10.0 ** (1.5 * mag + 4.8)


def bucket_by_period(df, freq='D'):
    """Resample to per-period count and summed energy. Index = period start."""
    work = df.copy()
    work['energy'] = magnitude_to_energy(work['mag'])
    grouped = work.set_index('time').resample(freq)
    buckets = grouped.agg(count=('mag', 'size'), energy=('energy', 'sum'))
    # keep only periods that actually have events
    buckets = buckets[buckets['count'] > 0]
    return buckets


def _bar_width(index):
    """Bar width (in matplotlib date-units = days) = 80% of the median bucket spacing."""
    if len(index) < 2:
        return 0.8
    spacings = np.diff(mdates.date2num(index))
    return 0.8 * float(np.median(spacings))


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, dpi=150)
    plt.close(fig)


def plot_frequency(buckets, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    width = _bar_width(buckets.index)
    ax.bar(buckets.index, buckets['count'], width=width, color='steelblue')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Date')
    ax.set_ylabel('Number of earthquakes')
    ax.set_title('Earthquake frequency over time')
    fig.tight_layout()
    _save(fig, out_dir, 'frequency.png')


def plot_magnitude(df, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.scatter(df['time'], df['mag'], s=10, color='darkred', alpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Time')
    ax.set_ylabel('Magnitude')
    ax.set_title('Magnitude over time')
    fig.tight_layout()
    _save(fig, out_dir, 'magnitude.png')


def plot_cumulative(df, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    cumulative = np.arange(1, len(df) + 1)
    ax.step(df['time'], cumulative, where='post', color='seagreen')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Time')
    ax.set_ylabel('Cumulative number of earthquakes')
    ax.set_title('Cumulative earthquake count')
    fig.tight_layout()
    _save(fig, out_dir, 'cumulative.png')


def plot_energy(buckets, out_dir):
    fig, ax = plt.subplots(figsize=(14, 4))
    width = _bar_width(buckets.index)
    ax.bar(buckets.index, buckets['energy'], width=width, color='darkorange')
    ax.set_yscale('log')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('Date')
    ax.set_ylabel('Energy released (joules, log scale)')
    ax.set_title('Seismic energy release over time')
    fig.tight_layout()
    _save(fig, out_dir, 'energy.png')


def main():
    # Path to the USGS catalog CSV. Change this to point at your data.
    input_path = Path(r"C:\Users\pnand\OneDrive\Nando\Raw Datasets\all_month.csv")
    freq = 'D'  # 'D' = daily, 'h' = hourly

    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        return

    df = load_catalog(input_path)
    if df.empty:
        print("No earthquake rows after cleaning/filtering — nothing to plot.")
        return

    out_dir = input_path.parent / 'graphs'
    buckets = bucket_by_period(df, freq=freq)
    if buckets.empty:
        print(f"No complete {freq} buckets produced - nothing to plot.")
        return

    plot_frequency(buckets, out_dir)
    plot_magnitude(df, out_dir)
    plot_cumulative(df, out_dir)
    plot_energy(buckets, out_dir)

    print(f"Plotted {len(df)} earthquakes ({freq} buckets) -> {out_dir}")


if __name__ == '__main__':
    main()
