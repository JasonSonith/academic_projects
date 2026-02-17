import argparse
import pandas as pd
from pathlib import Path


parser = argparse.ArgumentParser(description = "Parse csv files for channels and their amplitude")
parser.add_argument('--path', type = str, default = 'csv/channels/', help = "csv files to parse")
parser.add_argument('--output', type = str, default = 'csv/channels/', help = 'output directory')
args = parser.parse_args()

input_base = Path(args.path)
output_base = Path(args.output)

channels = ['HHN', 'HHZ', 'HHE']

def parse_files(file):
    print(f"Parsing {file}...")
    
    df = pd.read_csv(file)
    parent_folder = file.parent.parent.name
    
    for (network, station), group in df.groupby(['network', 'station']):
        
        wide = group.pivot_table(
            index = 'timestamp',
            columns = 'channel',
            values = 'amplitude',
            aggfunc= 'first'
        ).reset_index()
        
        ordered_cols = ['timestamp'] + [c for c in channels if c in wide.columns]
        remaining = [c for c in wide.columns if c not in ordered_cols]
        wide = wide[ordered_cols + remaining]
        
        if 'is_earthquake' in df.columns:
            earthquake_map = group.groupby('timestamp')['is_earthquake'].first()
            wide['is_earthquake'] = wide['timestamp'].map(earthquake_map)
        
        output_base.mkdir(parents= True, exist_ok= True)
        net_str = str(network).strip() if pd.notna(network) else ''
        sta_str = str(station).strip() if pd.notna(station) else ''
        output_file = output_base / f"{net_str}.{sta_str}_{file.stem}.csv"
        wide.to_csv(output_file, index = False)
        print(f"Saved to {output_file}")
        
    print("=" * 60)
    return file

def parse_by_channel(file):
    channels = {'HHN', 'HHZ', 'HHE'}
    
    if file.parent.name in channels:
        return
    
    df = pd.read_csv(file)
    
    for ch in channels:
        if ch in df.columns:
            print(f"Parsing {ch} from {file}...")
            
            if 'is_earthquake' in df.columns:
                new_df = df[['timestamp', ch, "is_earthquake"]].copy()
            else:
                new_df = df[['timestamp', ch]].copy()
            
            output_dir = output_base / ch
            output_dir.mkdir(parents=True, exist_ok=True)
            output_channel_file = output_dir / f"{file.stem}_{ch}.csv"
            new_df.to_csv(output_channel_file, index = False)
            
            print(f"Saved {output_channel_file} to {output_dir}")
        else:
            print(f"{ch} not found in {file}")

def main():
    for file in input_base.glob('*.csv'):
        #parsed_file = parse_files(file)
        parse_by_channel(file)

if __name__ == '__main__':
    main()