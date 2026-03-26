import pandas as pd
import numpy as np
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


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

                # Linear detrend: remove DC offset and instrument drift
                x = np.arange(len(ch_df))
                ch_df[ch_name] = ch_df[ch_name] - np.polyval(np.polyfit(x, ch_df[ch_name], 1), x)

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

    # ── Stage 4: Plot seismic data ─────────────────────────────────

    def _all_numeric_cols(self, df):
        for c in df.columns:
            if isinstance(c, int):
                continue
            try:
                float(c)
            except (ValueError, TypeError):
                return False
        return True

    def _find_channel_source(self, file):
        stem = file.stem
        for suffix in ('_target_NLPSA_normalized', '_target_NLPSA', '_normalized'):
            if stem.endswith(suffix):
                source_stem = stem[:-len(suffix)]
                candidates = [
                    file.parent / (source_stem + '.csv'),
                    file.parent.parent / (source_stem + '.csv'),
                    file.parent.parent / 'channels' / (source_stem + '.csv'),
                    file.parent.parent.parent / 'channels' / file.parent.name / (source_stem + '.csv'),
                ]
                for c in candidates:
                    if c.exists():
                        return c
                break
        return None

    def _infer_columns_from_source(self, file, ncols):
        source = self._find_channel_source(file)
        if source:
            src_df = self._read_file(source, nrows=0)
            cols = [c for c in src_df.columns if c != 'timestamp']
            if len(cols) == ncols:
                return list(cols)
        return None

    def plot_directory(self, directory):
        base = Path(directory)
        if not base.exists():
            print(f"Directory not found: {base}")
            return

        # Plot root-level CSVs
        self._plot_csvs_in(base)

        # Plot channel subdirectories
        for ch in self.CHANNELS:
            ch_dir = base / ch
            if ch_dir.is_dir():
                self._plot_csvs_in(ch_dir)

    def _plot_csvs_in(self, directory):
        files = list(self._glob_inputs(directory))
        if not files:
            return

        for file in files:
            df = self._read_file(file)
            # Detect headerless files: pandas assigns integer column names
            if self._all_numeric_cols(df):
                df = self._read_file(file, header=None)
                ncols = len(df.columns)
                ch_name = directory.name if directory.name in self.CHANNELS else None
                inferred = self._infer_columns_from_source(file, ncols)
                if inferred:
                    df.columns = inferred
                elif ncols == 2:
                    df.columns = [ch_name or 'ch_val', 'label']
                elif ncols == 1:
                    df.columns = [ch_name or 'norm_val']
                else:
                    df.columns = [f'col_{i}' for i in range(ncols)]

                # Inject timestamps from channel source for headerless NLPSA files
                if 'timestamp' not in df.columns:
                    source = self._find_channel_source(file)
                    if source:
                        ts = pd.read_csv(source, usecols=['timestamp'])
                        if len(ts) == len(df):
                            df.insert(0, 'timestamp', ts['timestamp'].values)

            # Detect x-axis
            if 'timestamp' in df.columns:
                x = pd.to_datetime(df['timestamp'], format='ISO8601')
                x_label = 'Time'
            else:
                x = np.arange(len(df))
                x_label = 'Sample'

            # Detect label column
            label = None
            for candidate in ('is_event', 'is_earthquake'):
                if candidate in df.columns:
                    label = df[candidate]
                    break
            if label is None:
                last_col = df.columns[-1]
                vals = df[last_col].dropna().unique()
                if set(vals).issubset({0, 1, 0.0, 1.0, True, False, 'True', 'False'}):
                    label = df[last_col].map({'True': 1, 'False': 0, True: 1, False: 0}).fillna(df[last_col]).astype(float)

            # Identify plottable columns
            skip = {'timestamp', 'is_event', 'is_earthquake'}
            if label is not None:
                last_col = df.columns[-1]
                if last_col not in ('is_event', 'is_earthquake'):
                    skip.add(last_col)
            plot_cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]

            if not plot_cols:
                continue

            display_stem = file.stem
            for _sfx in ('_target_NLPSA_normalized', '_target_NLPSA', '_normalized'):
                if display_stem.endswith(_sfx):
                    display_stem = display_stem[:-len(_sfx)]
                    break
            graphs_dir = directory / 'graphs' / display_stem
            graphs_dir.mkdir(parents=True, exist_ok=True)

            for col in plot_cols:
                fig, ax = plt.subplots(figsize=(14, 4))
                y = df[col].astype(float)

                if label is not None:
                    event_mask = label.astype(float) == 1
                    non_event = y.copy()
                    non_event[event_mask] = np.nan
                    event = y.copy()
                    event[~event_mask] = np.nan
                    ax.plot(x, non_event, color='blue', linewidth=0.4)
                    ax.plot(x, event, color='red', linewidth=0.4)
                else:
                    ax.plot(x, y, color='blue', linewidth=0.4)

                if x_label == 'Time':
                    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
                    fig.autofmt_xdate(rotation=30)
                ax.set_xlabel(x_label)
                ax.set_ylabel(col)
                ax.set_title(f'{display_stem} — {col}')
                plt.tight_layout()
                fig.savefig(graphs_dir / f'{col}.png', dpi=150)
                plt.close(fig)

            print(f"Plotted {len(plot_cols)} columns from {file.name} → {graphs_dir}")

    # ── Stage 5: Create Observation Sets ─────────────────────────

    def create_observation_sets(self, input_dir, output_dir, channel_dir, xlsx_path):
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        channel_dir = Path(channel_dir)
        xlsx_path = Path(xlsx_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # File-to-label mapping
        file_map = {
            'RNE1': 'IU.TATO_2017-02-22_12-00-00_non_event_target_NLPSA_normalized.csv',
            'RNE2': 'IU.TATO_2017-10-01_12-00-00_non_event_target_NLPSA_normalized.csv',
            'REV1': 'IU.TATO_2021-04-18_14-11-38_M5.9_event_target_NLPSA_normalized.csv',
            'REV2': 'IU.TATO_2021-04-18_14-14-36_M5.8_event_target_NLPSA_normalized.csv',
            'REV3': 'IU.TATO_2021-05-03_05-07-29_M5.5_event_target_NLPSA_normalized.csv',
            'REV4': 'IU.TATO_2023-05-11_13-33-13_M5.8_event_target_NLPSA_normalized.csv',
            'REV5': 'IU.TATO_2023-09-18_13-21-23_M6.3_event_target_NLPSA_normalized.csv',
            'REV6': 'IU.TATO_2023-10-16_10-42-12_M5.7_event_target_NLPSA_normalized.csv',
            'REV7': 'IU.TATO_2023-10-23_23-05-25_M5.9_event_target_NLPSA_normalized.csv',
        }

        # Channel file mapping (for event times)
        channel_file_map = {
            'RNE1': 'IU.TATO_2017-02-22_12-00-00_non_event.csv',
            'RNE2': 'IU.TATO_2017-10-01_12-00-00_non_event.csv',
            'REV1': 'IU.TATO_2021-04-18_14-11-38_M5.9_event.csv',
            'REV2': 'IU.TATO_2021-04-18_14-14-36_M5.8_event.csv',
            'REV3': 'IU.TATO_2021-05-03_05-07-29_M5.5_event.csv',
            'REV4': 'IU.TATO_2023-05-11_13-33-13_M5.8_event.csv',
            'REV5': 'IU.TATO_2023-09-18_13-21-23_M6.3_event.csv',
            'REV6': 'IU.TATO_2023-10-16_10-42-12_M5.7_event.csv',
            'REV7': 'IU.TATO_2023-10-23_23-05-25_M5.9_event.csv',
        }

        # Read all source CSVs
        dfs = {}
        file_info = {}
        for label, fname in file_map.items():
            path = input_dir / fname
            df = pd.read_csv(path, header=None)
            dfs[label] = df
            last_col = df.columns[-1]
            event_rows = df[df[last_col] == 1]
            event_row = int(event_rows.index[0]) + 1 if len(event_rows) > 0 else None
            file_info[label] = {
                'rows': len(df),
                'cols': len(df.columns),
                'event_row': event_row,
                'filename': fname,
            }

        # Read channel files for event times and power stats
        channel_info = {}
        channel_cols = ['HH1', 'HH2', 'HHZ']
        for label, fname in channel_file_map.items():
            path = channel_dir / fname
            df = pd.read_csv(path)
            event_df = df[df['is_event'] == 1] if 'is_event' in df.columns else pd.DataFrame()
            present = [c for c in channel_cols if c in df.columns]
            n_lt3 = int(df[present].isnull().any(axis=1).sum()) if len(present) == 3 else len(df)
            channel_info[label] = {
                'rows': len(df),
                'min_pv': df['power_val'].min() if 'power_val' in df.columns else '',
                'max_pv': df['power_val'].max() if 'power_val' in df.columns else '',
                'n_lt3': n_lt3,
                'event_row': int(event_df.index[0]) + 1 if len(event_df) > 0 else '',
                'event_start': event_df['timestamp'].iloc[0] if len(event_df) > 0 else '',
                'event_end': event_df['timestamp'].iloc[-1] if len(event_df) > 0 else '',
            }

        # Observation set definitions: (name, formula_label, components)
        # Components: list of (label, repeat_count)
        obs_sets = [
            ('NE1', 'NE1 (RNE1)', [('RNE1', 1)]),
            ('NE2', 'NE2 (RNE2 x 6)', [('RNE2', 6)]),
            ('EV1', 'EV1 (RNE2x2 + REV1)', [('RNE2', 2), ('REV1', 1)]),
            ('EV2', 'EV2 (RNE2x3 + REV3)', [('RNE2', 3), ('REV3', 1)]),
            ('EV3', 'EV3 (RNE2x3 + REV4)', [('RNE2', 3), ('REV4', 1)]),
            ('EV4', 'EV4 (RNE2x3 + REV5)', [('RNE2', 3), ('REV5', 1)]),
            ('EV5', 'EV5 (RNE2x3 + REV6)', [('RNE2', 3), ('REV6', 1)]),
            ('EV6', 'EV6 (RNE2x3 + REV7)', [('RNE2', 3), ('REV7', 1)]),
            ('EV7', 'EV7 (RNE1 + REV1)', [('RNE1', 1), ('REV1', 1)]),
            ('EV8', 'EV8 (RNE1 + REV3)', [('RNE1', 1), ('REV3', 1)]),
            ('EV9', 'EV9 (RNE1 + REV4)', [('RNE1', 1), ('REV4', 1)]),
            ('EV10', 'EV10 (RNE1 + REV5)', [('RNE1', 1), ('REV5', 1)]),
            ('EV11', 'EV11 (RNE1 + REV6)', [('RNE1', 1), ('REV6', 1)]),
            ('EV12', 'EV12 (RNE1 + REV7)', [('RNE1', 1), ('REV7', 1)]),
        ]

        N = 1100
        RATE = 100

        # Create concatenated CSVs and collect stats
        obs_stats = []
        for name, formula, components in obs_sets:
            parts = []
            noise_rows = 0
            event_label = None
            for label, count in components:
                for _ in range(count):
                    parts.append(dfs[label])
                    if label.startswith('RNE'):
                        noise_rows += file_info[label]['rows']
                    elif event_label is None:
                        event_label = label

            combined = pd.concat(parts, ignore_index=True)
            combined.to_csv(output_dir / f'{name}.csv', index=False, header=False)

            total = len(combined)
            if event_label and file_info[event_label]['event_row']:
                event_rec = noise_rows + file_info[event_label]['event_row']
            else:
                event_rec = None

            cutsets = total // N
            cutsets_before = event_rec // N if event_rec else None
            time_of_event = event_rec // RATE if event_rec else None

            obs_stats.append({
                'name': name,
                'formula': formula,
                'records': total,
                'event_rec': event_rec,
                'cutsets': cutsets,
                'cutsets_before': cutsets_before,
                'time_of_event': time_of_event,
            })
            print(f"Created {name}.csv: {total} records")

        # Write xlsx sheet
        self._write_observation_sheet(
            xlsx_path, file_info, channel_info, obs_stats, file_map, N, RATE
        )
        print(f"\nWrote FDSN-CORRECTED-ObservationSet sheet to {xlsx_path}")

    def _write_observation_sheet(self, xlsx_path, file_info, channel_info, obs_stats, file_map, N, RATE):
        from openpyxl import load_workbook

        wb = load_workbook(xlsx_path)
        sheet_name = 'FDSN-CORRECTED-ObservationSet'
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]
        ws = wb.create_sheet(sheet_name)

        labels_ordered = ['RNE1', 'RNE2', 'REV1', 'REV2', 'REV3', 'REV4', 'REV5', 'REV6', 'REV7']
        non_event_labels = ['RNE1', 'RNE2']
        event_labels = ['REV1', 'REV2', 'REV3', 'REV4', 'REV5', 'REV6', 'REV7']

        # Table 1 header (row 2-3)
        ws.cell(row=2, column=3, value='Power')
        ws.cell(row=2, column=4, value='Power')
        headers1 = ['#', 'Original', 'Min Val', 'Max Val', '# of records',
                     '# of records with < 3 sensors for power',
                     'Record # of Event', 'Event Start Time', 'Event End time']
        for j, h in enumerate(headers1):
            ws.cell(row=3, column=j + 1, value=h)

        # Table 1 data — non-event files (rows 4-5)
        row = 4
        for i, label in enumerate(non_event_labels, 1):
            ci = channel_info[label]
            ws.cell(row=row, column=1, value=i)
            ws.cell(row=row, column=2, value=channel_info[label].get('filename', file_map[label].replace('_target_NLPSA_normalized', '')))
            # Use the channel file name pattern
            ch_name = label.replace('RNE', 'IU.TATO_')
            ws.cell(row=row, column=2, value=f"IU.TATO_{file_map[label].split('IU.TATO_')[1].replace('_target_NLPSA_normalized.csv', '.csv')}")
            ws.cell(row=row, column=3, value=ci['min_pv'])
            ws.cell(row=row, column=4, value=ci['max_pv'])
            ws.cell(row=row, column=5, value=ci['rows'])
            ws.cell(row=row, column=6, value=ci['n_lt3'])
            row += 1

        # Table 1 data — event files (rows 6-12)
        for i, label in enumerate(event_labels, 1):
            ci = channel_info[label]
            ws.cell(row=row, column=1, value=i)
            ws.cell(row=row, column=2, value=f"IU.TATO_{file_map[label].split('IU.TATO_')[1].replace('_target_NLPSA_normalized.csv', '.csv')}")
            ws.cell(row=row, column=3, value=ci['min_pv'])
            ws.cell(row=row, column=4, value=ci['max_pv'])
            ws.cell(row=row, column=5, value=ci['rows'])
            ws.cell(row=row, column=6, value=ci['n_lt3'])
            ws.cell(row=row, column=7, value=ci['event_row'])
            ws.cell(row=row, column=8, value=ci['event_start'])
            ws.cell(row=row, column=9, value=ci['event_end'])
            row += 1

        # Blank rows
        row += 2

        # N parameter
        ws.cell(row=row, column=10, value='N:')
        ws.cell(row=row, column=11, value=N)
        row += 1

        # Table 2 header
        headers2 = ['', 'Observation Set', '# of records',
                     '# of records with < 3 sensors for power',
                     'Record # of Event', 'Event Start Time', 'Event End time',
                     '# of cutsets', '# of cutsets before event']
        for j, h in enumerate(headers2):
            ws.cell(row=row, column=j + 1, value=h)
        row += 1

        # Table 2 data — RNE1-REV7
        for label in labels_ordered:
            fi = file_info[label]
            ci = channel_info[label]
            ws.cell(row=row, column=1, value=label)
            ws.cell(row=row, column=2, value=fi['filename'])
            ws.cell(row=row, column=3, value=fi['rows'])
            ws.cell(row=row, column=4, value=ci['n_lt3'])
            if fi['event_row']:
                ws.cell(row=row, column=5, value=fi['event_row'])
                ws.cell(row=row, column=6, value=ci['event_start'])
                ws.cell(row=row, column=7, value=ci['event_end'])
            ws.cell(row=row, column=8, value=fi['rows'] // N)
            ws.cell(row=row, column=9, value=fi['event_row'] // N if fi['event_row'] else 0)
            row += 1

        # Blank rows + parameters
        row += 2
        ws.cell(row=row, column=7, value='Collection Rate (Hz)')
        ws.cell(row=row, column=8, value=RATE)
        row += 1
        ws.cell(row=row, column=7, value='N:')
        ws.cell(row=row, column=8, value=N)
        row += 1
        ws.cell(row=row, column=7, value='Cutset Time Window (sec):')
        ws.cell(row=row, column=8, value=N / RATE)
        row += 2

        # Table 3 header
        headers3 = ['', '', '# of records', 'Record # of Event',
                     '# of cutsets', '# of cutsets before event', 'Time of Event']
        for j, h in enumerate(headers3):
            ws.cell(row=row, column=j + 1, value=h)
        row += 1

        # Table 3 data — observation sets
        for stat in obs_stats:
            ws.cell(row=row, column=2, value=stat['formula'])
            ws.cell(row=row, column=3, value=stat['records'])
            ws.cell(row=row, column=4, value=stat['event_rec'] if stat['event_rec'] else '')
            ws.cell(row=row, column=5, value=stat['cutsets'])
            ws.cell(row=row, column=6, value=stat['cutsets_before'] if stat['cutsets_before'] is not None else '')
            ws.cell(row=row, column=7, value=stat['time_of_event'] if stat['time_of_event'] is not None else '')
            row += 1

        # Parameters table
        row += 2
        params = [('N', 1000, 1100), ('B', 8, 12), ('S', 2, 4),
                  ('D', 2, 4), ('W', 20, 50), ('L', 20, 50), ('M', 20, 50)]
        for name, v1, v2 in params:
            ws.cell(row=row, column=4, value=name)
            ws.cell(row=row, column=5, value=v1)
            ws.cell(row=row, column=6, value=v2)
            row += 1

        wb.save(xlsx_path)

    def plot_all(self, base_path):
        base = Path(base_path)
        dirs = [
            base / 'channels' / 'fdsn_rounded',
            base / 'target_NLPSA' / 'fdsn_rounded',
            base / 'normalized_NLPSA' / 'fdsn_rounded',
        ]
        for d in base.glob('*.csv'):
            print(f"\n{'=' * 60}\nPlotting {d}\n{'=' * 60}")
            self.plot_directory(d)

def main():
    p = Preprocess()

    # Stage 1: Parse channels — pivot into wide format
    # p.parse_fdsn_events('csv/master_files/fdsn_files/processed/', 'csv_corrected/channels/fdsn_rounded/')
    # p.split_by_channel('csv_corrected/channels/fdsn_rounded')

    # # Stage 2: Drop timestamps, extract targets
    #p.extract_targets('test_data/channels/', 'test_data/target_NLPSA/')

    # # Stage 3: Min-max normalize to [-1,1], binary labels
    # p.normalize('csv_corrected/target_NLPSA/fdsn_rounded/', 'csv_corrected/normalized_NLPSA/fdsn_rounded/')

    # Stage 4: Generate plots
    p.plot_directory('test_data/normalized_NLPSA/')

    # Stage 5: Create observation sets
    # p.create_observation_sets(
    #     'csv_corrected/normalized_NLPSA/fdsn_rounded/',
    #     'csv_corrected/Observation Set/',
    #     'csv_corrected/channels/fdsn_rounded/',
    #     'csv/datainfo.xlsx',
    # )

if __name__ == '__main__':
    main()
    
    