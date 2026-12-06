import os
import pandas as pd
from tqdm import tqdm


def load_battery_data(folder_path):
    print("\n📦 Scanning dataset folder...")

    all_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]
    print(f"📁 Found {len(all_files)} CSV files\n")

    dataframes = []

    for file in tqdm(all_files, desc="Loading files", unit="file"):
        file_path = os.path.join(folder_path, file)
        df = pd.read_csv(file_path, low_memory=False)
        dataframes.append(df)

    print("\n✅ All files loaded successfully.")

    return pd.concat(dataframes, ignore_index=True)
