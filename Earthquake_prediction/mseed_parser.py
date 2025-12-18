import argparse
import csv
import numpy as np
from obspy import read
from pathlib import Path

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
    "location": None, #longitude/latitude
    "channel": None, #what is being measured and how (Sample rate, instrument type, orientation)
    "sampling_rate": None, #how many samples being processed per second
    "starttime": None, #when recordings begin
}

#mseed specific data
mseed_data = {
    """
    data quality is a single character describing the quality of data (D,R,Q,M)
    D: Raw data with no quality control
    R: Raw data with some quality control
    Q: Quality controlled data
    M: Merged data from multiple locations
    """
    "dataquality": None,

    """
    Encoding describes how the amplitude values are stored or compressed in binary files
    which includes compresed integers (most common), raw integers, floating points,
    and the ASCII text representation
    """
    "encoding": None,

    "record_length": None #size of each mseed block in bytes
}

#hashmap holding all the datavalues
attributes = {
    'data': data,
    'metadata': metadata,
    'mseed_data': mseed_data
}

def mseed_parser(file):
    print(f"Parsing {file}...")
    stream = read(file)
    #trace data

    for trace in stream:
        #getting amplitude values
        data["amplitude"] = trace.data

        #getting metadata and returning none for a null value
        stats = trace.stats
        metadata.update({key: getattr(stats,key, None) for key in metadata})

        #timestamp for each sample
        times = [attributes["start_time"] + (i / attributes["sampling_rate"]) for i in range (len(attributes["amplitude"]))]

        #mseed specific metadata
        mseed_stats = getattr(stats, "mseed", None)

        #updating dictionary with mseed specific data
        if mseed_stats:
            mseed_data.update({key: getattr(mseed_stats, key, None) for key in mseed_data})
        
        #timestamp for each sample
        times = [metadata["starttime"] + (i / metadata["sampling_rate"]) for i in range (len(data["amplitude"]))]

        output = Path(output_csv) / (file.stem + ".csv")
        with open(output, 'w', newline = '') as f:
            writer = csv.writer(f)
            writer.writerow(attributes.keys()) #puts attributes key values as headers on first row

            # putting relavant data associated with timestamp in each row
            for t,d in zip(times,data):
                writer.writerow([
                    t,d,
                    network,
                    station,
                    location,
                    channel,
                    sampling_rate,
                    start_time,
                    data_quality,
                    encoding,
                    record_length
                ])

        #writing to a text file
        txt_output = Path(output_txt) / (file.stem + ".txt")
        with open (txt_output, 'w') as f:
            #writing attributes
            f.write("\t".join(attributes)+ "\n")
            
            for t,d in zip(times,data):
                pass


    print(f"Finished writing {file} to {output}!")
    print(f"Finished writing {file} to {txt_output}\n")

def main():
    for file in path.glob("*.mseed"):
        mseed_parser(file)

if __name__ == "__main__":
    main()