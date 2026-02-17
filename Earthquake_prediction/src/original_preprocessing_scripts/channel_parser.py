import argparse
from collections import defaultdict
from obspy import read
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description = 'Parsing csv files by day and channel')
parser.add_argument('--path', required = False, default = 'csv/master_files/')
args = parser.parse_args()

output = Path('csv/channels')
output.mkdir(exist_ok=True, parents = True)

if args.path:
    path = Path(args.path)

def get_data(file):
    stream = read(file)
    print('Parsing {file}....')
    
    channel_data = {}
    timestamps = None
    
    channels = ['HHN', 'HHZ', 'HHE']
    
    for trace in stream:
        
        for channel in channels:
            channel_id = f"{trace.stats.network}.{trace.stats.station}.{trace.stats.location}.{channel}"
            channel_data[channel_id] = trace.data
            
            if timestamps is None:
                base_starttime = trace.stats.starttime
                base_rate = trace.stats.sampling_rate
                base_length = len(trace.data)
                timestamps = [base_starttime + (i / base_rate) for i in range(base_length)]
            
            else:
                
                if (trace.stats.starttime != base_starttime or
                    trace.stats.sampling_rate != base_rate or
                    len(trace.data) != base_length):
                    
                    print(f"WARNING: {channel_id} does not align with other traces!")
        
    df = pd.DataFrame(channel_data)
    df.insert(0, 'timestamp', timestamps)
    df.to_csv(output / f"{file.stem}_wide.csv", index = False)
    
    print(f"Finished parsing {file}!")
    print("=" * 60)

for file in path.rglob('*.mseed'):
    get_data(file)
    