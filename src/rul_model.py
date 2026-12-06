import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


def train_rul_model(df):

    print("\nPreparing RUL model...")

    # -------------------------------------------------
    # Make Safe Copy
    # -------------------------------------------------
    df = df.copy()

    # -------------------------------------------------
    # Check Required Columns
    # -------------------------------------------------
    required_columns = [
        "cycle_index",
        "thermal_stress",
        "voltage_charger"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # -------------------------------------------------
    # Generate RUL
    # -------------------------------------------------
    max_cycle = df["cycle_index"].max()

    print("Generating realistic RUL values...")

    df["RUL"] = max_cycle - df["cycle_index"]
    df["RUL"] = df["RUL"].clip(lower=0)

    # -------------------------------------------------
    # Feature Selection
    # -------------------------------------------------
    features = [
        "cycle_index",
        "thermal_stress",
        "voltage_charger"
    ]

    X = df[features]
    y = df["RUL"]

    mask = y.notna()
    X = X[mask]
    y = y[mask]

    print(f"Training on {len(X)} samples")

    # -------------------------------------------------
    # Train/Test Split
    # -------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model = RandomForestRegressor(
        n_estimators=20,
        max_depth=8,
        random_state=42,
        n_jobs=1   # stable for Streamlit
    )

    model.fit(X_train, y_train)

    # -------------------------------------------------
    # Evaluation
    # -------------------------------------------------
    y_pred = model.predict(X_test)

    print("\n📊 RUL Model Results")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("R2:", r2_score(y_test, y_pred))

    # -------------------------------------------------
    # Plot Actual vs Predicted
    # -------------------------------------------------
    plt.figure()
    plt.scatter(y_test[:10000], y_pred[:10000], alpha=0.3)
    plt.xlabel("Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.title("RUL Prediction Performance")
    plt.show()

    # -------------------------------------------------
    # Save Model
    # -------------------------------------------------
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/rul_model.pkl")

    print("RUL model saved successfully.")

    return model