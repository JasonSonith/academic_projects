import argparse
from collections import defaultdict
from obspy import read
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description = "Tool to parse mseed into txt and csv")
parser.add_argument('-p','--path',type = str, required = False)
args = parser.parse_args()
path = Path(args.path) if args.path else Path("mseed_data")

#creating directories for csv and txt file outputs
output_csv = Path("csv/")
output_txt = Path("txt/")
output_csv.mkdir(exist_ok = True)
output_txt.mkdir(exist_ok = True)

#all stream data for each trace
data = {
    "timestamp": None,
    "amplitude": None
}

metadata = {
    "network": None, #organization running the stations
    "station": None, #Specific seismometer location
    "location": None, #00 for primary sensor and 10 for secondary sensor in a borehole
    "channel": None, #what is being measured and how (Sample rate, instrument type, orientation)
    "sampling_rate": None, #how many samples being processed per second
    "starttime": None, #when recordings begin
}

#mseed specific data
mseed_data = {
    "dataquality": None, #D: Raw data, R: raw with quality control, Q: Quality controlled, M: Merged
    "encoding": None, #how amplitudes values are stored (compressed ints, floats, ASCII)
    "record_length": None, #size of each mseed block in bytes
    "number_of_records": None #single data block in mseed file which is a chunk of compressed samples
}

#hashmap holding all the datavalues
attributes = {}

#parsing all data from each trace
def get_trace_data(stream, trace):
    #getting amplitude values
    data["amplitude"] = trace.data

    #getting metadata and returning none for a null value
    stats = trace.stats
    metadata.update({key: getattr(stats,key, None) for key in metadata})

    #mseed specific metadata
    mseed_stats = getattr(stats, "mseed", None)

    #updating dictionary with mseed specific data
    if mseed_stats:
        mseed_data.update({key: getattr(mseed_stats, key, None) for key in mseed_data})
    
    #timestamp for each sample
    data["timestamp"] = [metadata["starttime"] + (i / metadata["sampling_rate"]) for i in range (len(data["amplitude"]))]

    #puts all data values in a single dict
    attributes = {**data, **metadata, **mseed_data}

def mseed_parser(file):
    print(f"Parsing {file}...")
    stream = read(file)
    
    dfs = [] #pandas dataframe storage

    #lists for sensors
    sensors = defaultdict(list)

    #parses each trace of each stream
    for trace in stream:
        #getting all sensors
        sensor= f"{trace.stats.network}.{trace.stats.station}.{trace.stats.location}"
        sensors[sensor].append(trace)
        num_sensors = len(sensors)

        #extracting trace data
        attributes = get_trace_data(stream, trace)

        #write to dataframe
        dfs.append(pd.DataFrame(attributes))
    
    #concatenate all traces from dfs
    df = pd.concat(dfs, ignore_index = True)
    
    #writes to csv
    output = Path(output_csv) / (file.stem + ".csv")
    df.to_csv(output, index = False)

    #Writing file per station/location
    for station_loc, traces in sensors.items():
        station_dfs = []
        for trace in traces:
            attributes = get_trace_data(stream, trace)
            station_dfs.append(pd.DataFrame(attributes))
        station_df = pd.concat(station_dfs, ignore_index = True)
        station_df.to_csv(output_csv / f"{file.stem}_{station_loc}.csv", index = False)

    #writing to a text file
    txt_output = Path(output_txt) / (file.stem + ".txt")
    df.to_csv(txt_output, index = False, sep='\t')

    #getting number of records
    num_records = len(df['number_of_records'])

    #getting timestamp from first and last record
    first_timestamp = df['timestamp'].iloc[0]
    last_timestamp = df['timestamp'].iloc[-1]

    print(f"Finished writing {file} to {output}!")
    print(f"Finished writing {file} to {txt_output}!")
    print(f"Number of records in {file}: {num_records}")
    print(f"Timestamp at first record: {first_timestamp}")
    print(f"Timestamp at last record: {last_timestamp}")
    print(f"{file} has {num_sensors} sensors: {sensors.keys()}")
    print('=' * 60)

def main():
    for file in path.glob("*.mseed"):
        mseed_parser(file)

if __name__ == "__main__":
    main()