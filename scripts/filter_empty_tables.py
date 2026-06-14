import sys
sys.path.append('src')
import pandas as pd
import os
import shutil

corrected_dir = 'data/extracted_tables/corrected'
rejected_dir = 'data/extracted_tables/rejected'
os.makedirs(rejected_dir, exist_ok=True)

files = os.listdir(corrected_dir)
moved = 0
kept = 0

for f in files:
    path = os.path.join(corrected_dir, f)
    try:
        df = pd.read_csv(path)
        total_cells = df.size
        nan_cells = df.isnull().sum().sum()
        nan_ratio = nan_cells / total_cells if total_cells > 0 else 1
        first_cell = str(df.iloc[0,0]) if not df.empty else ''

        if nan_ratio > 0.8 or len(first_cell) > 100:
            shutil.move(path, os.path.join(rejected_dir, f))
            moved += 1
        else:
            kept += 1
    except:
        shutil.move(path, os.path.join(rejected_dir, f))
        moved += 1

print(f'Kept   : {kept} real corrections')
print(f'Removed: {moved} empty/garbage tables')
