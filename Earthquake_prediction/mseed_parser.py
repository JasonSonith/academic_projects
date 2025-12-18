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
    "dataquality": None, #D: Raw data, R: raw with quality control, Q: Quality controlled, M: Merged
    "encoding": None, #how amplitudes values are stored (compressed ints, floats, ASCII)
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

            #creating header from all attributes and writing them to csv header
            headers = [key for d in attributes.values() for key in d.keys()]
            writer.writerow(headers)
            # putting relavant data associated with timestamp in each row
            for timestamp,amp in zip(times,data["amplitude"]):
                writer.writerow([
                    timestamp,
                    amp,
                    #unpacks metadata and mseed data
                    *metadata.values(),
                    *mseed_data.values()
                ])


        #writing to a text file
        txt_output = Path(output_txt) / (file.stem + ".txt")
        with open (txt_output, 'w') as f:
            #writing attributes
            f.write("\t".join(headers)+ "\n")
            
            for timestamp, amp in zip(times, data["amplitude"]):
                row = [
                    str(timestamp),
                    str(amp),
                    *[str(value) for value in metadata.values()],
                    *[str(value) for value in mseed_data.values()]
                ]
                f.write("\t".join(row) + "\n")


    print(f"Finished writing {file} to {output}!")
    print(f"Finished writing {file} to {txt_output}\n!")

def main():
    for file in path.glob("*.mseed"):
        mseed_parser(file)

if __name__ == "__main__":
    main()