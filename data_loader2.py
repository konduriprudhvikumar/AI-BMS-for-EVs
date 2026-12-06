import os
import pandas as pd

def load_battery_data(folder_path):
    print("Inside load_battery_data...")

    all_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]
    print(f"Found {len(all_files)} CSV files")

    dataframes = []

    for i, file in enumerate(all_files[:3]):  # LOAD ONLY FIRST 3 FILES
        print(f"Loading file {i+1}: {file}")
        file_path = os.path.join(folder_path, file)
        df = pd.read_csv(file_path)
        dataframes.append(df)

    return pd.concat(dataframes, ignore_index=True)
