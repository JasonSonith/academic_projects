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

for file in path.rglob('*.csv'):
    output_dir = get_target(file)
    print(f"Finished parsing {file} to {output_dir}!")
    print('=' * 60)