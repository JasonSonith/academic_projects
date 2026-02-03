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

    if file.parent.name == 'event':
        df.to_csv(output / f"{file.stem}_target_NLPSA_event.csv", header = False, index = False)
    elif file.parent.name == 'non_event':
        df.to_csv(output / f"{file.stem}_target_NLPSA_non-event.csv", header = False, index = False)
    
    return output

for file in path.rglob('*.csv'):
    output_dir = get_target(file)
    print(f"Finished parsing {file} to {output_dir}!")
    print('=' * 60)