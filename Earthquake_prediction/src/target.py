import pandas as pd
from pathlib import Path

path = Path('csv/channels')
output = Path('csv/target_NLPSA')
output.mkdir(exist_ok = True, parents = True)

def get_target(file):
    print(f"Parsing {file}...")
    df = pd.read_csv(file)
    df = df.drop(columns = 'timestamp')
    df = df.dropna(axis=1, how='all')  # Drop entirely empty columns

    output_file = output / f"{file.stem}_target_NLPSA.csv"
    df.to_csv(output_file, index= False, header = False)
    
    return output_file

def parse_by_channel():
    channels = {'HHN', 'HHZ', 'HHE'}
    
    for ch in channels:
        channel_dir = path / ch
        
        for file in channel_dir.glob('*csv'):
            df = pd.read_csv(file)
            if ch in df.columns:
                print(f"Parsing {ch} from {file}...")
                
                if 'is_earthquake' in df.columns:
                    new_df = df[[ch, "is_earthquake"]].copy()
                
                else:
                    new_df = df[[ch]].copy()
                
                output_dir = output / ch
                output_dir.mkdir(parents=True, exist_ok=True)
                output_channel_file = output_dir / f"{file.stem}_target_NLPSA.csv"
                
                new_df.to_csv(output_channel_file, index = False, header = False)
                print(f"Saved {output_channel_file} to {output_dir}")
            else:
                print(f"{ch} not found in {file}")

for file in path.rglob('*.csv'):
    #output_file = get_target(file)
    #print(f"Finished parsing {file} to {output_file}!")
    pass

parse_by_channel()
print('=' * 60)