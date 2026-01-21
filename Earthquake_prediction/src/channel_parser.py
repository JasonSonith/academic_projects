import argparse
from collections import defaultdict
from obspy import read
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description = 'Parsing csv files by day and channel')
