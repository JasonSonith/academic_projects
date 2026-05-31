import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from pathlib import Path


def load_catalog(path):
    """Read a USGS catalog CSV; return earthquakes-only, mag-present, time-sorted."""
    df = pd.read_csv(path)
    df['time'] = pd.to_datetime(df['time'], utc=True, format='ISO8601')
    df = df.dropna(subset=['mag'])
    df = df[df['type'] == 'earthquake']
    df = df.sort_values('time').reset_index(drop=True)
    return df
