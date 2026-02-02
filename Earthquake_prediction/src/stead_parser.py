from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from pathlib import Path
import seisbench.data as sbd

#for category noise for non events and 'earthquake_local' for events
def parse_sample_value(val):
    
    if val is None or val == '':
        return None
    
    if isinstance(val,str):
        val = val.strip('[]')
    
    try:
        return int(float(val))
    
    except (ValueError, TypeError):
        return None
    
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
        waveform, meta = stead.get_sample(i)
        
        sampling_rate = 100.0
        n_samples = waveform.shape[1]
        
        # p and s wave arrival indicies
        p_arrival = parse_sample_value(meta.get('trace_p_arrival_sample'))
        s_arrival = parse_sample_value(meta.get('trace_s_arrival_sample'))
        coda_end = parse_sample_value(meta.get('trace_coda_end_sample'))
        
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
        
        for ch_idx, channel in enumerate(channels):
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
                    'timestamp': timestamp.isoformat() + 'Z',
                    'amplitude' : int(waveform[ch_idx, sample_idx]),
                    'network' : meta.get('network_code', ''),
                    'station': meta.get('station_code', ''),
                    'location': meta.get('station_location_code', '00') or '00',
                    'channel': str(channel_code),
                    'sampling_rate': sampling_rate,
                    'start time': start_time,
                    'is_earthquake': is_earthquake,
                    'phase': phase,
                    'p_arrival': p_arrival,
                    's_arrival': s_arrival,
                    'coda_end': coda_end,
                    'magnitude': meta.get('source_magnitude'),
                    'source_distance_km': meta.get('source_distance_km'),
                    'trace_name' : meta.get('trace_name'),
                    'num_records': len(channels) * num_traces * n_samples
                }
                all_rows.append(row)
            
        traces_processed += 1
        print(f"Processed trace {traces_processed}/{num_traces} - {meta.get('trace_name')}")
        
    df = pd.DataFrame(all_rows)
    
    output = output_path / f"{category}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    output.parent.mkdir(parents= True, exist_ok= True)
    
    df.to_csv(output, index = False)
    print(f"Saved {len(df):,} records to {output}")
    
    return df
    
def main():
    event = Path('csv/stead_files/event')
    event.mkdir(parents= True, exist_ok= True)
    
    non_event = Path('csv/stead_files/non_event')
    non_event.mkdir(parents= True, exist_ok= True)
    
    #exporting event file to csv first
    export_to_csv(event, 'earthquake_local')
    export_to_csv(non_event, 'noise')
    
if __name__ == '__main__':
    main()