import os
import joblib
import pandas as pd

from src.data_loader import load_battery_data
from src.preprocessing import clean_data
from src.feature_engineering import (
    create_soc,
    create_thermal_stress,
    create_soh
)

# -------------------------------------------------
# Load trained models
# -------------------------------------------------
soc_model = joblib.load("models/soc_model.pkl")
soh_model = joblib.load("models/soh_model.pkl")
rul_model = joblib.load("models/rul_model.pkl")

print("\n🚀 Running AI BMS Prediction...\n")

# -------------------------------------------------
# Load and prepare dataset
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "dataset", "regular_alt_batteries")

df = load_battery_data(data_path)
df = clean_data(df)
df = create_soc(df)
df = create_thermal_stress(df)
df = create_soh(df)

# -------------------------------------------------
# Select realistic battery condition (avoid zero rows)
# -------------------------------------------------
filtered_df = df[(df["SOC"] > 20) & (df["SOH"] > 20)]

if filtered_df.empty:
    print("⚠ No valid sample found. Using random row.")
    sample = df.sample(1)
else:
    sample = filtered_df.sample(1)

print("🔎 Actual Values From Dataset:")
print("Actual SOC:", sample["SOC"].values[0])
print("Actual SOH:", sample["SOH"].values[0])

# -------------------------------------------------
# Prepare model inputs
# -------------------------------------------------

# SOC model input
soc_input = sample[[
    "voltage_charger",
    "voltage_load",
    "current_load",
    "temperature_battery",
    "mode"
]]

# SOH model input
soh_input = sample[[
    "temperature_battery",
    "temperature_mosfet",
    "temperature_resistor",
    "mission_type"
]]

# RUL model input
rul_input = pd.DataFrame([{
    "cycle_index": sample.index[0],
    "thermal_stress": sample["thermal_stress"].values[0],
    "voltage_charger": sample["voltage_charger"].values[0]
}])

# -------------------------------------------------
# Predictions
# -------------------------------------------------
soc_pred = soc_model.predict(soc_input)[0]
soh_pred = soh_model.predict(soh_input)[0]
rul_pred = rul_model.predict(rul_input)[0]

# -------------------------------------------------
# Display Results
# -------------------------------------------------
print("\n🔋 AI BMS Prediction Results")
print("Predicted SOC:", soc_pred)
print("Predicted SOH:", soh_pred)
print("Predicted RUL:", rul_pred)