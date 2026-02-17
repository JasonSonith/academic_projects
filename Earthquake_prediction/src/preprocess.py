import pandas as pd
from pathlib import Path
import shutil


class Preprocess:

    CHANNELS = ['HHN', 'HHZ', 'HHE']

    # ── Stage 1: Parse and split by channel (csv_channel_parser) ─────

    def parse_channels(self, input_path, output_path):
        input_base = Path(input_path)
        output_base = Path(output_path)

        for file in input_base.glob('*.csv'):
            self.parse_files(file, output_base)
            self.split_by_channel(file, output_base)

    def parse_files(self, file, output_base):
        print(f"Parsing {file}...")

        df = pd.read_csv(file)
        parent_folder = file.parent.parent.name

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

            if 'is_earthquake' in df.columns:
                earthquake_map = group.groupby('timestamp')['is_earthquake'].first()
                wide['is_earthquake'] = wide['timestamp'].map(earthquake_map)

            output_base.mkdir(parents=True, exist_ok=True)
            net_str = str(network).strip() if pd.notna(network) else ''
            sta_str = str(station).strip() if pd.notna(station) else ''
            output_file = output_base / f"{net_str}.{sta_str}_{file.stem}.csv"
            wide.to_csv(output_file, index=False)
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
                new_df.to_csv(output_channel_file, index=False)

                print(f"Saved {output_channel_file} to {output_dir}")
            else:
                print(f"{ch} not found in {file}")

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
        df.to_csv(output_file, index=False, header=False)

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

                    new_df.to_csv(output_channel_file, index=False, header=False)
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
            self._normalize_file(file, output_base)

        self.normalize_by_channel(input_base, output_base)

    def normalize_file(self, file, output_base):
        print(f"Normalizing {file}...")
        df = pd.read_csv(file, header=None)
        df = self._normalize_columns(df)
        df = self._bool_conversion(df)
        df.to_csv(output_base / f"{file.stem}_normalized.csv", index=False, header=False)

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
        df[label_col] = labels.map({'True': 1, 'False': 0, True: 1, False: 0})
        return df

    def normalize_by_channel(self, input_base, output_base):
        for ch in self.CHANNELS:
            channel_dir = input_base / ch

            for file in channel_dir.glob('*.csv'):
                df = pd.read_csv(file, header=None)
                print(f"Parsing {ch} from {file}...")

                if len(df.columns) >= 2:
                    new_df = self._bool_conversion(df)
                else:
                    new_df = df.copy()

                new_df = self.normalize_columns(new_df)

                output_dir = output_base / ch
                output_dir.mkdir(parents=True, exist_ok=True)
                output_channel_file = output_dir / f"{file.stem}_normalized.csv"

                new_df.to_csv(output_channel_file, index=False, header=False)
                print(f"Saved {output_channel_file.name} to {output_dir}")
            print('=' * 60)

def main():
    p = Preprocess()
    p.parse_channels('csv/channels/', 'csv/channels/')
    p.extract_targets('csv/channels/', 'csv/target_NLPSA/')
    p.normalize('csv/target_NLPSA/', 'csv/normalized_NLPSA/')
    
if __name__ == 'main':
    main()