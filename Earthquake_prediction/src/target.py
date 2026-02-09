import pandas as pd
from pathlib import Path

path = Path('csv/channels/')
output = Path('csv/target_per_day/')
output.mkdir(exist_ok = True, parents = True)

def get_target(file):
    print(f"Parsing {file}...")
    df = pd.read_csv(file)
    df = df.drop(columns = 'timestamp')
    df = df.dropna(axis=1, how='all')  # Drop entirely empty columns

    output_file = output / f"{file.stem}_target_NLPSA.csv"
    df.to_csv(output_file, index= False, header = False)
    
    return output_file

def parse_by_channel(file):
    channels = ['HHN', 'HHZ', 'HHE']
    df = pd.read_csv(file)
    
    for ch in channels:
        if ch in df.columns:
            print(f"Parsing {ch} from {file}...")
            new_df = df[[ch, "is_earthquake"]].copy()
            output_dir = output / ch
            output_dir.mkdir(parents=True, exist_ok=True)
            output_channel_file = output_dir / f"{file.stem}_{ch}.csv"
            new_df.to_csv(output_channel_file, index = False, header = False)
            print(f"Saved {output_channel_file} to {output_dir}")
        else:
            print(f"{ch} not found in {file}")

for file in path.rglob('*.csv'):
    output_file = get_target(file)
    print(f"Finished parsing {file} to {output_file}!")
    parse_by_channel(output_file)
    print('=' * 60)