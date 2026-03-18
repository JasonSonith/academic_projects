import pandas as pd
import numpy as np
from pathlib import Path
import shutil


class Preprocess:

    CHANNELS = ['HHN', 'HHZ', 'HHE', 'HH1', 'HH2']

    def _add_power_val(self, df):
        channel_cols = [c for c in self.CHANNELS if c in df.columns]
        if not channel_cols:
            return df
        power = np.sqrt((df[channel_cols] ** 2).sum(axis=1))
        label_col = next((c for c in ('is_event', 'is_earthquake') if c in df.columns), None)
        if label_col:
            idx = df.columns.get_loc(label_col)
            df.insert(idx, 'power_val', power)
        else:
            df['power_val'] = power
        return df

    def _write_csv(self, df, path, header=True):
        df.to_csv(path, index=False, header=header)

    def _read_file(self, path, **kwargs):
        path = Path(path)
        if path.suffix.lower() == '.xlsx':
            return pd.read_excel(path, **kwargs)
        return pd.read_csv(path, **kwargs)

    def _glob_inputs(self, directory, recursive=False):
        base = Path(directory)
        fn = base.rglob if recursive else base.glob
        return [f for ext in ('*.csv', '*.xlsx') for f in fn(ext)]

    # ── Stage 1: Parse and split by channel (csv_channel_parser) ─────

    def parse_channels(self, input_path, output_path):
        input_base = Path(input_path)
        output_base = Path(output_path)

        for file in self._glob_inputs(input_base, recursive=True):
            self.parse_files(file, output_base)
            self.split_by_channel(output_base)

    def parse_files(self, file, output_base):
        print(f"Parsing {file}...")

        df = self._read_file(file)

        for (network, station), group in df.groupby(['network', 'station']):

            wide = group.pivot_table(
                index='timestamp',
                columns='channel',
                values='amplitude',
                aggfunc='first'
            ).reset_index()

            ordered_cols = ['timestamp'] + [c for c in self.CHANNELS if c in wide.columns]
            remaining = [c for c in wide.columns if c not in ordered_cols]
            wide = wide[ordered_cols + remaining]

            label_col = None
            if 'is_earthquake' in df.columns:
                label_col = 'is_earthquake'
            elif 'is_event' in df.columns:
                label_col = 'is_event'

            if label_col:
                earthquake_map = group.groupby('timestamp')[label_col].first()
                wide['is_earthquake'] = wide['timestamp'].map(earthquake_map)

            wide = self._add_power_val(wide)

            output_base.mkdir(parents=True, exist_ok=True)
            net_str = str(network).strip() if pd.notna(network) else ''
            sta_str = str(station).strip() if pd.notna(station) else ''
            output_file = output_base / f"{net_str}.{sta_str}_{file.stem}.csv"
            self._write_csv(wide, output_file)
            print(f"Saved to {output_file}")

        print("=" * 60)

    def split_by_channel(self, input_base):
        input_base = Path(input_base)
        for file in self._glob_inputs(input_base):
            df = self._read_file(file)
            for ch in self.CHANNELS:
                if ch in df.columns:
                    print(f"Parsing {ch} from {file}...")
                    if 'is_earthquake' in df.columns:
                        new_df = df[['timestamp', ch, 'is_earthquake']].copy()
                    elif 'is_event' in df.columns:
                        new_df = df[['timestamp', ch, 'is_event']].copy()
                    else:
                        new_df = df[['timestamp', ch]].copy()
                    output_dir = input_base / ch
                    output_dir.mkdir(parents=True, exist_ok=True)
                    output_channel_file = output_dir / f"{file.stem}_{ch}.csv"
                    self._write_csv(new_df, output_channel_file)
                    print(f"Saved {output_channel_file} to {output_dir}")
                else:
                    print(f"{ch} not found in {file}")

    def reorganize_by_channel(self, directory):
        """Move flat CSVs into channel subdirectories based on channel in filename."""
        import re
        import subprocess
        import time
        base = Path(directory).resolve()
        pattern = re.compile(r'\.(' + '|'.join(self.CHANNELS) + r')[_.]')

        for file in list(self._glob_inputs(base)):
            match = pattern.search(file.name)
            if match:
                ch = match.group(1)
                dest_dir = base / ch
                dest_dir.mkdir(parents=True, exist_ok=True)
                win_src = subprocess.check_output(['wslpath', '-w', str(file)]).decode().strip()
                win_dst = subprocess.check_output(['wslpath', '-w', str(dest_dir / file.name)]).decode().strip()
                # Retry up to 5 times; Windows Defender may briefly lock files
                for attempt in range(5):
                    result = subprocess.run(
                        ['powershell.exe', '-Command', f'Move-Item -Path "{win_src}" -Destination "{win_dst}" -Force'],
                        capture_output=True, text=True
                    )
                    if result.returncode == 0:
                        break
                    time.sleep(2)
                else:
                    raise RuntimeError(f"Failed to move {file.name} after 5 attempts: {result.stderr}")
                print(f"Moved {file.name} → {ch}/")

    def merge_channel_files(self, event_dir, output_path):
        event_dir = Path(event_dir)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        files = list(self._glob_inputs(event_dir))
        if not files:
            print(f"No input files found in {event_dir}")
            return

        # Group files by (network, station)
        groups = {}
        for f in files:
            df_head = self._read_file(f, nrows=1)
            net = str(df_head['network'].iloc[0]).strip() if 'network' in df_head.columns else ''
            sta = str(df_head['station'].iloc[0]).strip() if 'station' in df_head.columns else ''
            groups.setdefault((net, sta), []).append(f)

        for (net, sta), chan_files in groups.items():
            merged = None
            is_event_series = None

            for f in chan_files:
                df = self._read_file(f)
                ch_name = str(df['channel'].iloc[0]).strip() if 'channel' in df.columns else f.stem

                # Round to nearest 10 ms to align channels with slightly different start times
                df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True).dt.round('10ms')

                label_col = 'is_event' if 'is_event' in df.columns else ('is_earthquake' if 'is_earthquake' in df.columns else None)

                if label_col and is_event_series is None:
                    is_event_series = df[['timestamp', label_col]].rename(columns={label_col: 'is_event'})

                ch_df = df[['timestamp', 'amplitude']].rename(columns={'amplitude': ch_name})

                if merged is None:
                    merged = ch_df
                else:
                    merged = merged.merge(ch_df, on='timestamp', how='inner')

            merged = merged.sort_values('timestamp').reset_index(drop=True)

            if is_event_series is not None:
                merged = merged.merge(is_event_series, on='timestamp', how='left')
                merged['is_event'] = merged['is_event'].ffill().bfill()

            ordered = ['timestamp'] + [c for c in ['HH1', 'HH2', 'HHZ', 'HHN', 'HHE'] if c in merged.columns]
            remaining = [c for c in merged.columns if c not in ordered and c != 'is_event']
            col_order = ordered + remaining + (['is_event'] if 'is_event' in merged.columns else [])
            merged = merged[col_order]
            merged = self._add_power_val(merged)

            out_file = output_path / f"{net}.{sta}_{event_dir.name}.csv"
            self._write_csv(merged, out_file)
            print(f"Saved {out_file}")

    def parse_fdsn_events(self, input_path, output_path):
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        for subdir in sorted(input_path.iterdir()):
            if subdir.is_dir():
                print(f"Processing event folder: {subdir.name}")
                self.merge_channel_files(subdir, output_path)

    # ── Stage 2: Extract targets / drop timestamps (target) ─────────

    def extract_targets(self, input_path, output_path):
        input_base = Path(input_path)
        output_base = Path(output_path)
        output_base.mkdir(exist_ok=True, parents=True)

        for file in self._glob_inputs(input_base):
            self.get_target(file, output_base)

        self.target_by_channel(input_base, output_base)

    def get_target(self, file, output_base):
        print(f"Parsing {file}...")
        df = self._read_file(file)
        df = df.drop(columns='timestamp')
        df = df.dropna(axis=1, how='all')

        output_file = output_base / f"{file.stem}_target_NLPSA.csv"
        self._write_csv(df, output_file, header=False)

        print(f"Finished parsing {file} to {output_file}!")
        return output_file

    def target_by_channel(self, input_base, output_base):
        for ch in self.CHANNELS:
            channel_dir = input_base / ch

            for file in self._glob_inputs(channel_dir):
                df = self._read_file(file)
                if ch in df.columns:
                    print(f"Parsing {ch} from {file}...")

                    if 'is_earthquake' in df.columns:
                        new_df = df[[ch, 'is_earthquake']].copy()
                    else:
                        new_df = df[[ch]].copy()

                    output_dir = output_base / ch
                    output_dir.mkdir(parents=True, exist_ok=True)
                    output_channel_file = output_dir / f"{file.stem}_target_NLPSA.csv"

                    self._write_csv(new_df, output_channel_file, header=False)
                    print(f"Saved {output_channel_file} to {output_dir}")
                else:
                    print(f"{ch} not found in {file}")

    # ── Stage 3: Normalize (normalized_NLPSA) ───────────────────────

    def normalize(self, input_path, output_path):
        input_base = Path(input_path)
        output_base = Path(output_path)
        shutil.rmtree(output_base, ignore_errors=True)
        output_base.mkdir(exist_ok=True, parents=True)

        for file in self._glob_inputs(input_base):
            self.normalize_file(file, output_base)

        self.normalize_by_channel(input_base, output_base)

    def normalize_file(self, file, output_base):
        print(f"Normalizing {file}...")
        df = self._read_file(file, header=None)
        df = self.normalize_columns(df)
        df = self.bool_conversion(df)
        self._write_csv(df, output_base / f"{file.stem}_normalized.csv", header=False)

        print(f"Finished normalizing {file} to {output_base}!")
        print('=' * 60)
        return df

    def normalize_columns(self, df):
        channel_cols = df.columns[:-1]

        for col in channel_cols:
            df[col] = pd.to_numeric(df[col])
            x_max = df[col].max()
            x_min = df[col].min()
            print(f"Column: {col}, Min: {x_min}, Max: {x_max}")

            if x_max != x_min:
                df[col] = 2 * (df[col] - x_min) / (x_max - x_min) - 1
            else:
                df[col] = 0

        return df

    def bool_conversion(self, df):
        label_col = df.columns[-1]
        labels = df[label_col]
        df[label_col] = labels.map({'True': 1, 'False': 0, True: 1, False: 0, 0: 0, 1: 1})
        return df

    def normalize_by_channel(self, input_base, output_base):
        for ch in self.CHANNELS:
            channel_dir = input_base / ch

            for file in self._glob_inputs(channel_dir):
                df = self._read_file(file, header=None)
                print(f"Parsing {ch} from {file}...")

                if len(df.columns) >= 2:
                    new_df = self.bool_conversion(df)
                else:
                    new_df = df.copy()

                new_df = self.normalize_columns(new_df)

                output_dir = output_base / ch
                output_dir.mkdir(parents=True, exist_ok=True)
                output_channel_file = output_dir / f"{file.stem}_normalized.csv"

                self._write_csv(new_df, output_channel_file, header=False)
                print(f"Saved {output_channel_file.name} to {output_dir}")
            print('=' * 60)

def main():
    p = Preprocess()

    # Stage 1: Parse channels — pivot into wide format
    p.parse_fdsn_events('csv/master_files/fdsn_files/processed/', 'csv/channels/fdsn_rounded/')
    p.split_by_channel('csv/channels/fdsn_rounded')

    # Stage 2: Drop timestamps, extract targets
    p.extract_targets('csv/channels/fdsn_rounded/', 'csv/target_NLPSA/fdsn_rounded/')

    # Stage 3: Min-max normalize to [-1,1], binary labels
    p.normalize('csv/target_NLPSA/fdsn_rounded/', 'csv/normalized_NLPSA/fdsn_rounded/')

if __name__ == '__main__':
    main()
    
    