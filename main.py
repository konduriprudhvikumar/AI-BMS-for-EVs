import os

from src.data_loader import load_battery_data
from src.preprocessing import clean_data
from src.feature_engineering import (
    create_soc,
    create_thermal_stress,
    create_soh,
    create_rul
)
from src.soc_model import train_soc_model
from src.soh_model import train_soh_model
from src.rul_model import train_rul_model
from src.feature_engineering import create_rul
def main():
    print("\n🚀 Starting AI-Driven Battery Management System Training...\n")

    # -------------------------------------------------
    # Dataset Path (main.py is in project root)
    # -------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    data_path = os.path.join(
        BASE_DIR,
        "dataset",
        "regular_alt_batteries"
    )

    print(f"📂 Dataset path: {data_path}")

    if not os.path.exists(data_path):
        print("❌ Dataset folder not found!")
        return

    # -------------------------------------------------
    # STEP 1 — Load Dataset
    # -------------------------------------------------
    print("\n[1/4] Loading dataset...")
    df = load_battery_data(data_path)

    # -------------------------------------------------
    # STEP 2 — Clean Data
    # -------------------------------------------------
    print("\n[2/4] Cleaning data...")
    df = clean_data(df)

    # -------------------------------------------------
    # STEP 3 — Feature Engineering
    # -------------------------------------------------
    print("\n[3/4] Feature engineering...")
    df = create_soc(df)
    df = create_thermal_stress(df)
    df = create_soh(df)
    df = create_rul(df)

    print("\n🔍 Checking Target Distributions...\n")

    print("\nVoltage Charger stats:")
    print(df["voltage_charger"].describe())

    print("\nVoltage Load stats:")
    print(df["voltage_load"].describe())
    print("Unique SOC values:", df["SOC"].unique()[:10])
    print("Unique SOH values:", df["SOH"].unique()[:10])
    # -------------------------------------------------
    # STEP 4 — Train SOC Model
    # -------------------------------------------------
    models_folder = os.path.join(BASE_DIR, "models")

    soc_model_path = os.path.join(models_folder, "soc_model.pkl")
    soh_model_path = os.path.join(models_folder, "soh_model.pkl")
    rul_model_path = os.path.join(models_folder, "rul_model.pkl")


    # ---- SOC ----
    if os.path.exists(soc_model_path):
        print("\n✅ SOC model already exists. Skipping training.")
    else:
        print("\n[4/6] Training SOC model...")
        train_soc_model(df)


    # ---- SOH ----
    if os.path.exists(soh_model_path):
        print("\n✅ SOH model already exists. Skipping training.")
    else:
        print("\n[5/6] Training SOH model...")
        train_soh_model(df)


    # ---- RUL ----
    if os.path.exists(rul_model_path):
        print("\n✅ RUL model already exists. Skipping training.")
    else:
        print("\n[6/6] Training RUL model...")
        train_rul_model(df)


    print("\nAI BMS Training Completed Successfully 🚀")


if __name__ == "__main__":
    main()
