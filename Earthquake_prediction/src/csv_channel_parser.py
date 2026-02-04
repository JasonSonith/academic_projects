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
<<<<<<< HEAD
    df['station_channel'] = (
        df['network'].fillna('').astype(str).str.strip() + '.' +
        df['station'].fillna('').astype(str).str.strip() + '.' +
        df['location'].fillna('').astype(str).str.strip() + '.' +
        df['channel'].fillna('').astype(str).str.strip()
    )
    
    df['station_channel'] = df['station_channel'].str.lstrip('.')
    
    result = df[['timestamp', 'station_channel', 'amplitude']]
    
=======
>>>>>>> b688b623f694ba2597a9bcff3d4c4c6a01b0e8f1
    parent_folder = file.parent.parent.name
    
    for (network, station), group in df.groupby(['network', 'station']):
        
        wide = group.pivot_table(
            index = 'timestamp',
            columns = 'channel',
            values = 'amplitude',
            aggfunc= 'first'
        ).reset_index()
        
        earthquake_map = group.groupby('timestamp')['is_earthquake'].first()
        wide['is_earthquake'] = wide['timestamp'].map(earthquake_map)
        output_base.mkdir(parents= True, exist_ok= True)
        
        net_str = str(network).strip() if pd.notna(network) else ''
        sta_str = str(station).strip() if pd.notna(station) else ''
        output_file = output_base / f"{net_str}.{sta_str}_{file.stem}_{parent_folder}.csv"
        wide.to_csv(output_file, index = False)
        print(f"Saved to {output_file}")
        
    print("=" * 60)