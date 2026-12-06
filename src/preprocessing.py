import pandas as pd

def clean_data(df):
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")

    # Convert numeric columns safely
    numeric_columns = [
        "voltage_charger",
        "temperature_battery",
        "voltage_load",
        "current_load",
        "temperature_mosfet",
        "temperature_resistor",
        "mission_type",
        "mode",
        "time"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill NaN values
    df["voltage_load"] = df["voltage_load"].fillna(0)
    df["current_load"] = df["current_load"].fillna(0)
    df["temperature_mosfet"] = df["temperature_mosfet"].fillna(df["temperature_battery"])
    df["temperature_resistor"] = df["temperature_resistor"].fillna(df["temperature_battery"])
    df["mission_type"] = df["mission_type"].fillna(0)

    return df
