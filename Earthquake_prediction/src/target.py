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
        output_dir = output / 'event'
    elif file.parent.name == 'non_event':
        output_dir = output /'non_event'
    else:
        output_dir = output

    output_dir.mkdir(parents = True, exist_ok=True)
    df.to_csv(output_dir / f"{file.stem}_target_NLPSA.csv", header = False, index = False)
    
    return output_dir

for file in path.rglob('*.csv'):
    output_dir = get_target(file)
    print(f"Finished parsing {file} to {output_dir}!")
    print('=' * 60)