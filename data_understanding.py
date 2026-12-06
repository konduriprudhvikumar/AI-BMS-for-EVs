import pandas as pd
import os

base_path = "C:\Users\pragnya\Desktop\AI_BMS_Project\dataset"

files = os.listdir(base_path)
print("Files:", files)

file_path = os.path.join(base_path, files[0])
df = pd.read_csv(file_path)

print(df.head())
print(df.columns)
print(df.info())

# 🔹 Add this part
print("Unique mode values:")
print(df["mode"].unique())

print("\nMode value counts:")
print(df["mode"].value_counts())

# Convert time
df["start_time"] = pd.to_datetime(df["start_time"])

# Fill NaN values
df["voltage_load"] = df["voltage_load"].fillna(0)
df["current_load"] = df["current_load"].fillna(0)
df["temperature_mosfet"] = df["temperature_mosfet"].fillna(df["temperature_battery"])
df["temperature_resistor"] = df["temperature_resistor"].fillna(df["temperature_battery"])
df["mission_type"] = df["mission_type"].fillna(0)

print("Null values after cleaning:")
print(df.isnull().sum())

# Approximate SOC from charger voltage
V_min = 6.0
V_max = 8.4

df["SOC_estimated"] = ((df["voltage_charger"] - V_min) / (V_max - V_min)) * 100

# Clip values between 0 and 100
df["SOC_estimated"] = df["SOC_estimated"].clip(0, 100)

print(df["SOC_estimated"].describe())