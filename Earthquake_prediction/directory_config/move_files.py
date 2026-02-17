from pathlib import Path
import shutil

src = Path("csv/stead_files/non_event/parts/")
dst = Path("csv/stead_files/")

for file in src.iterdir():
    shutil.move(str(file), dst)
    print(f"Moved {file.name} to {dst}")