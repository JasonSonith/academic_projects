import pandas as pd
from pathlib import Path
import shutil

path = Path('csv/target_NLPSA/')
output = Path('csv/normalized_NLPSA')
shutil.rmtree(output, ignore_errors = True)
output.mkdir(exist_ok = True)

def normalize(file):
    df = pd.read_csv(file, header = None)
    df = df.apply(pd.to_numeric)
    
    for col in df.columns:
        x_max = df[col].max()
        x_min = df[col].min()
        print(f"Column: {col}, Min: {x_min}, Max: {x_max}")
        
        if x_max != x_min:
            df[col] = 2 * (df[col] - x_min) / (x_max - x_min) - 1
        else:
            df[col] = 0
    
    df.to_csv(output / f"{file.stem}_normalized.csv", index=False, header=False)

for file in path.rglob('*.csv'):
    print(f"Normalizing {file}...")
    normalize(file)
    print(f"Finished normalizing {file}!")
    print(f'=' * 60)