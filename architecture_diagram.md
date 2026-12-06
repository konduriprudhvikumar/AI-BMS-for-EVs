graph TD
%% Data Sources
A[dataset/ CSV Files<br/>regular_alt_batteries<br/>second_life_batteries<br/>recommissioned_batteries] -->|load_battery_data| B[src/data_loader.py]

    %% Preprocessing Pipeline
    B -->|clean_data| C[src/preprocessing.py]
    C -->|features:<br/>create_soc<br/>create_soh<br/>create_rul<br/>thermal_stress| D[src/feature_engineering.py]

    %% Training Pipeline (main.py)
    D -->|train_soc_model| E1[src/soc_model.py<br/>RandomForestRegressor<br/>soc_model.pkl]
    D -->|train_soh_model| E2[src/soh_model.py<br/>RandomForestRegressor<br/>soh_model.pkl]
    D -->|train_rul_model| E3[src/rul_model.py<br/>RandomForestRegressor<br/>rul_model.pkl]

    %% Entry Points
    F[main.py] -->|orchestrates| B
    F --> C
    F --> D
    F --> E1 & E2 & E3

    %% Deployment/Inference (app.py)
    E1 & E2 & E3 -->|joblib.load| G[app.py Streamlit UI]
    G -->|inputs:<br/>voltage_charger/load<br/>current_load<br/>temperatures<br/>cycle_index<br/>mode/mission_type| H[Predict SOC/SOH/RUL]
    H -->|save to| I[battery_data.db<br/>SQLite]
    H -->|forecast_degradation<br/>fault detection<br/>AI explanations| J[Dashboards<br/>Plotly Charts<br/>Trends/Forecasts]

    %% Other
    K[predict.py] -.->|uses src modules| H

    %% Styling
    classDef data fill:#e1f5fe
    classDef src fill:#f3e5f5
    classDef models fill:#fff3e0
    classDef app fill:#e8f5e8

    class A data
    class B,C,D,E1,E2,E3 src
    class E1,E2,E3 models
    class G,I,J app
