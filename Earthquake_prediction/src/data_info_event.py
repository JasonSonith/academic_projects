import pandas as pd
from pathlib import Path


def parse_file(read):
    print(f"Reading from {read}....")
    df = pd.read_csv(read)
    info = {}
    info['num_records'] = df.at[0, 'number_of_records']
    info['min_val'] = df['amplitude'].min()
    info['max_val'] = df['amplitude'].max()
    info['start_time'] = df['timestamp'].min()
    info['end_time'] = df['timestamp'].max()
    
    return info

def main():
    files = [
        'csv/10-45-00.003.csv',
        'csv/14-30-00.003.csv',
        'csv/17-59-59.998.csv'
        ]
    
    for file in files:
        file = Path(file)
        info = parse_file(file)
    
        for key, value in info.items():
            print(f"{key}: {value}")
        
        print('=' * 60)

if __name__ == '__main__':
    main()