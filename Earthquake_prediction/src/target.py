import pandas as pd
from pathlib import Path

path = Path('csv/channels/')
output = Path('csv/target_NLPSA')
output.mkdir(exist_ok = True)

def get_target(file):
    print(f"Parsing {file}...")
    df = pd.read_csv(file)
    df = df.drop(columns = 'timestamp')
    df.to_csv(output / f"{file.stem}_target_NLPSA.csv", header = False, index = False)

for file in path.rglob('*'):
    get_target(file)
    print(f"Finished parsing {file}!")
    print('=' * 60)