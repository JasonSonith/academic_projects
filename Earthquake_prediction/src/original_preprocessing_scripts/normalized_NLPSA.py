import pandas as pd
from pathlib import Path
import shutil

path = Path('csv/target_NLPSA/')
output = Path('csv/normalized_NLPSA')
shutil.rmtree(output, ignore_errors = True)
output.mkdir(exist_ok = True, parents= True)

def normalize_file(file):
    print(f"Normalizing {file}...")
    df = pd.read_csv(file, header = None)
    df = normalize(df)
    df = bool_conversion(df)
    df.to_csv(output / f"{file.stem}_normalized.csv", index=False, header=False)
    
    print(f"Finished normalizing {file} to {output}!")
    print('=' * 60)
    return df

def normalize(df):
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

def bool_conversion(df):
    label_col = df.columns[-1]
    labels = df[label_col]
    df[label_col] = labels.map({'True': 1, 'False': 0, True: 1, False: 0})
    return df

def parse_by_channel():
    channels = {'HHN', 'HHZ', 'HHE'}
    
    for ch in channels:
        channel_dir = path / ch
        
        for file in channel_dir.glob('*csv'):
            df = pd.read_csv(file, header = None)
            print(f"Parsing {ch} from {file}...")
            
            if len(df.columns) >= 2:
                new_df = bool_conversion(df)
            
            else:
                new_df = df.copy()
            
            new_df = normalize(new_df)
            
            output_dir = output / ch
            output_dir.mkdir(parents=True, exist_ok=True)
            output_channel_file = output_dir / f"{file.stem}_normalized.csv"
            
            new_df.to_csv(output_channel_file, index = False, header = False)
            print(f"Saved {output_channel_file.name} to {output_dir}")
        print('=' * 60)

for file in path.glob('*.csv'):
    normalize_file(file)

parse_by_channel()