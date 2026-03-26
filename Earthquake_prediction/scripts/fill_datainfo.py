import pandas as pd
from pathlib import Path

src_dir = Path('csv/channels/fdsn_rounded')
xlsx = Path('csv/datainfo.xlsx')

rows = []
channel_cols = ['HH1', 'HH2', 'HHZ']

for f in sorted(src_dir.glob('*.csv')):
    df = pd.read_csv(f)
    present_channels = [c for c in channel_cols if c in df.columns]

    min_pv = df['power_val'].min()
    max_pv = df['power_val'].max()
    n_records = len(df)

    # rows where at least one of the 3 channels is absent or NaN
    n_lt3 = int(df[[c for c in channel_cols if c in df.columns]]
                .isnull().any(axis=1).sum())
    if len(present_channels) < 3:
        n_lt3 = n_records   # entire file has <3 channels

    event_rows = df[df['is_event'] == 1] if 'is_event' in df.columns else pd.DataFrame()
    if not event_rows.empty:
        rec_num = int(event_rows.index[0]) + 1   # 1-based
        evt_start = event_rows['timestamp'].iloc[0]
        evt_end   = event_rows['timestamp'].iloc[-1]
    else:
        rec_num = evt_start = evt_end = ''

    rows.append({
        'File': f.name,
        'Min Power Val': min_pv,
        'Max Power Val': max_pv,
        '# of Records': n_records,
        '# of Records < 3 Channels': n_lt3,
        'Record # of Event': rec_num,
        'Event Start Time': evt_start,
        'Event End Time': evt_end,
    })

result = pd.DataFrame(rows)

# Write to FDSN-ROUNDED sheet (replace if exists)
with pd.ExcelWriter(xlsx, engine='openpyxl', mode='a',
                    if_sheet_exists='replace') as writer:
    result.to_excel(writer, sheet_name='FDSN-ROUNDED', index=False)

print("Done.")
print(result.to_string())
