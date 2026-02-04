import pandas as pd
from pathlib import Path
import shutil

path = Path('csv/target_per_day/')
output = Path('csv/normalized_NLPSA')
shutil.rmtree(output, ignore_errors = True)
output.mkdir(exist_ok = True, parents= True)

def normalize(file):
    df = pd.read_csv(file, header = None)
    label_col = df.columns[-1]
    labels = df[label_col]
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

    df[label_col] = labels.map({'True': 1, 'False': 0, True: 1, False: 0})
    df.to_csv(output / f"{file.stem}_normalized.csv", index=False, header=False)
    
    return output

for file in path.rglob('*.csv'):
    print(f"Normalizing {file}...")
    output_dir = normalize(file)
    print(f"Finished normalizing {file} to {output_dir}!")
    print('=' * 60)