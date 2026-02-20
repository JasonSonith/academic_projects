import pandas as pd
from pathlib import Path
import shutil


class Preprocess:

    CHANNELS = ['HHN', 'HHZ', 'HHE', 'HH1', 'HH2']

    def _write_csv(self, df, path, header=True):
        df.to_csv(path, index=False, header=header)

    # ── Stage 1: Parse and split by channel (csv_channel_parser) ─────

    def parse_channels(self, input_path, output_path):
        input_base = Path(input_path)
        output_base = Path(output_path)

        for file in input_base.rglob('*.csv'):
            self.parse_files(file, output_base)
            self.split_by_channel(file, output_base)

    def parse_files(self, file, output_base):
        print(f"Parsing {file}...")

        df = pd.read_csv(file)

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

            output_base.mkdir(parents=True, exist_ok=True)
            net_str = str(network).strip() if pd.notna(network) else ''
            sta_str = str(station).strip() if pd.notna(station) else ''
            output_file = output_base / f"{net_str}.{sta_str}_{file.stem}.csv"
            self._write_csv(wide, output_file)
            print(f"Saved to {output_file}")

        print("=" * 60)

    def split_by_channel(self, file, output_base):
        channels_set = set(self.CHANNELS)

        if file.parent.name in channels_set:
            return

        df = pd.read_csv(file)

        for ch in self.CHANNELS:
            if ch in df.columns:
                print(f"Parsing {ch} from {file}...")

                if 'is_earthquake' in df.columns:
                    new_df = df[['timestamp', ch, 'is_earthquake']].copy()
                else:
                    new_df = df[['timestamp', ch]].copy()

                output_dir = output_base / ch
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

        for file in list(base.glob('*.csv')):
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

    # ── Stage 2: Extract targets / drop timestamps (target) ─────────

    def extract_targets(self, input_path, output_path):
        input_base = Path(input_path)
        output_base = Path(output_path)
        output_base.mkdir(exist_ok=True, parents=True)

        for file in input_base.glob('*.csv'):
            self.get_target(file, output_base)

        self.target_by_channel(input_base, output_base)

    def get_target(self, file, output_base):
        print(f"Parsing {file}...")
        df = pd.read_csv(file)
        df = df.drop(columns='timestamp')
        df = df.dropna(axis=1, how='all')

        output_file = output_base / f"{file.stem}_target_NLPSA.csv"
        self._write_csv(df, output_file, header=False)

        print(f"Finished parsing {file} to {output_file}!")
        return output_file

    def target_by_channel(self, input_base, output_base):
        for ch in self.CHANNELS:
            channel_dir = input_base / ch

            for file in channel_dir.glob('*.csv'):
                df = pd.read_csv(file)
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

        for file in input_base.glob('*.csv'):
            self.normalize_file(file, output_base)

        self.normalize_by_channel(input_base, output_base)

    def normalize_file(self, file, output_base):
        print(f"Normalizing {file}...")
        df = pd.read_csv(file, header=None)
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

            for file in channel_dir.glob('*.csv'):
                df = pd.read_csv(file, header=None)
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
    p.parse_channels('csv/fdsn_files/unprocessed/', 'csv/channels/fdsn/')

    # Move flat files into channel subdirectories (HH1/, HH2/, HHZ/)
    p.reorganize_by_channel('csv/channels/fdsn/')

    # Stage 2: Drop timestamps, extract targets
    p.extract_targets('csv/channels/fdsn/', 'csv/target_NLPSA/fdsn_target_nlpsa/')

    # Stage 3: Min-max normalize to [-1,1], binary labels
    p.normalize('csv/target_NLPSA/fdsn_target_nlpsa/', 'csv/normalized_NLPSA/fdsn_normalized_NLPSA/')

if __name__ == '__main__':
    main()