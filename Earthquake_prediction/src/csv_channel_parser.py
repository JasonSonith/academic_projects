import argparse
import pandas as pd
from pathlib import Path


parser = argparse.ArgumentParser(description = "Parse csv files for channels and their amplitude")
parser.add_argument('--path', type = str, default = 'csv/master_files', help = "csv files to parse")
parser.add_argument('--output', type = str, default = 'csv/channels', help = 'output directory')
args = parser.parse_args()

input_base = Path(args.path)
output_base = Path(args.output)

channels = ['HHN', 'HHZ', 'HHE']

for file in input_base.rglob('*.csv'):
    print(f"Parsing {file}...")
    
    df = pd.read_csv(file)
    df['station_channel'] = (
        df['network'].fillna('').astype(str).str.strip() + '.' +
        df['station'].fillna('').astype(str).str.strip() + '.' +
        df['location'].fillna('').astype(str).str.strip() + '.' +
        df['channel'].fillna('').astype(str).str.strip()
    )
    
    df['station_channel'] = df['station_channel'].str.lstrip('.')
    
    result = df[['timestamp', 'station_channel', 'amplitude']]
    
    parent_folder = file.parent.parent.name

    if parent_folder == 'event':
        output_dir = output_base / 'event'
    
    elif parent_folder == 'non_event':
        output_dir = output_base / 'non_event'
    
    output_dir.mkdir(parents = True, exist_ok = True)
    
    wide = df.pivot_table (
        index = 'timestamp',
        columns = 'station_channel',
        values = 'amplitude',
        aggfunc = 'first'
    ).reset_index()

    # Drop columns that are entirely empty
    wide = wide.dropna(axis=1, how='all')

    output_file = output_dir / f"{file.stem}_wide.csv"
    wide.to_csv(output_file, index = False)
    print(f"Saved: {output_file}")
    print("=" * 60)