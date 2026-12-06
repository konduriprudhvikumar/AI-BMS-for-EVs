import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


def train_soc_model(df):

    features = [
        "voltage_charger",
        "voltage_load",
        "current_load",
        "temperature_battery",
        "mode"
    ]

    X = df[features]
    y = df["SOC"]

    # Remove NaN safely
    mask = y.notna()
    X = X[mask]
    y = y[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
    n_estimators=20,
    max_depth=8,
    random_state=42,
    n_jobs=1   # ✅ change here
)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n📊 SOC Model Results")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("R2:", r2_score(y_test, y_pred))

    # -------------------------------------------------
    # Plot Actual vs Predicted
    # -------------------------------------------------
    plt.figure()
    plt.scatter(y_test[:10000], y_pred[:10000], alpha=0.3)
    plt.xlabel("Actual SOC")
    plt.ylabel("Predicted SOC")
    plt.title("SOC Prediction Performance")
    plt.show()

    # -------------------------------------------------
    # Feature Importance
    # -------------------------------------------------
    importance = pd.Series(model.feature_importances_, index=X.columns)
    print("\n🔍 SOC Feature Importance:")
    print(importance.sort_values(ascending=False))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/soc_model.pkl")

    return model