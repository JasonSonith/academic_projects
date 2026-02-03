import pandas as pd
from pathlib import Path
import shutil

path = Path('csv/target_per_day/')
output = Path('csv/normalized_NLPSA')
shutil.rmtree(output, ignore_errors = True)
output.mkdir(exist_ok = True, parents= True)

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
    
    file_name = file.parent.name
    
    if file_name == 'event':
        output_dir = output / 'event'
    
    elif file_name == 'non_event':
        output_dir = output / 'non_event'
    else:
        output_dir = output
    output_dir.mkdir(exist_ok=True, parents = True)
    df.to_csv(output_dir / f"{file.stem}_normalized.csv", index=False, header=False)
    
    return output_dir

for file in path.rglob('*.csv'):
    print(f"Normalizing {file}...")
    output_dir = normalize(file)
    print(f"Finished normalizing {file} to {output_dir}!")
    print('=' * 60)