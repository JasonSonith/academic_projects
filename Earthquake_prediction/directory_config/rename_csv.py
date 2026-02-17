from pathlib import Path
import re

files = Path('csv/stead_files/non_event/parts/')
parent_folder = files.parent.name

for file in files.rglob('*.csv'):
    match = re.search(r'part_\d+', file.name)
    name = file.rename(files / f"{match.group()}_{parent_folder}.csv")
    print(f"{file.name} renamed to {name} in {files}")