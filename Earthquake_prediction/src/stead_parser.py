from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from pathlib import Path
import seisbench.data as sbd

#for category noise for non events and 'earthquake_local' for events
def export_to_csv(output_path, category, num_traces = 10):
    stead = sbd.STEAD()
    all_rows = []
    
    df_meta = stead.metadata
    
    #gets indicies of each category and puts it into a list
    if category == 'noise':
        filtered_indicies = df_meta[df_meta['trace_category'] == 'noise'].index.tolist()
    
    else:
        filtered_indicies = df_meta[df_meta['trace_category'] == 'earthquake_local'].index.tolist()
    
    all_rows = []
    traces_processed = 0
    
    for i in filtered_indicies:
        
        if traces_processed >= num_traces:
            break
        
        #waveform is the amplitude and meta is the info such as magnitude
        waveform, meta = stead[i]
        
        sampling_rate = 100.0
        n_samples = waveform.shape[1]
        
        # p and s wave arrival indicies
        p_arrival = meta.get('trace_p_arrival_sample')
        s_arrival = meta.get('trace_s_arrival_sample')
        coda_end = meta.get('trace_coda_end_sample')
        
        #parse timestamps
        start_time_str = meta.get('trace_start_time')
        
        if start_time_str:
            start_time = pd.to_datetime(start_time_str)
        else:
            start_time = pd.Timestamp('1970-01-01')
        
        #getting channels
        channels = ['E', 'N', 'Z']
        receiver_type = meta.get('receiver_type', 'HH')
        
        if not receiver_type:
            receiver_type = 'HH'
        
        for i, channel in enumerate(channels):
            channel_code = f"{receiver_type}{channel}"
        
            for sample_idx in range(n_samples):
                time_offset = timedelta(seconds = sample_idx / sampling_rate)
                timestamp = start_time + time_offset
            
            if category == 'noise' or p_arrival is None:
                is_earthquake = False
            
            else:
                #marks if earthquake is true or false depending on if its past p waves and before coda
                is_earthquake = (sample_idx >= p_arrival and (sample_idx <= coda_end or coda_end is None))
            
            #phase for each category
            if category == 'noise' or p_arrival is None:
                phase = 'noise'
            
            elif sample_idx < p_arrival:
                phase = 'pre_event'
            
            elif s_arrival and sample_idx < s_arrival:
                phase = 'p_wave'
            
            elif coda_end and sample_idx <= coda_end:
                phase = 's_wave_coda'
            
            else:
                phase = 'post_event'
            
            row = {
                'timestamp': timestamp.isoformat + 'Z',
                'amplitude' : int(waveform[i, sample_idx]),
                'network' : meta.get('network', ''),
                'station': meta.get('station', ''),
                'location': meta.get('station_location_code', '00') or '00'
            }
    
def main():
    event = Path('csv/stead_files/event')
    event.mkdir(exist_ok= True)
    
    non_event = Path('csv/stead_files/non_event')
    non_event.mkdir(exist_ok= True)
    
    #exporting event file to csv first
    export_to_csv(event, 'earthquake_local')
    export_to_csv(non_event, 'noise')
    
if __name__ == '__main__':
    main()