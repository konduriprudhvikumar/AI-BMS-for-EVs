import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import sqlite3
from datetime import datetime

# ---------------- DATABASE FUNCTIONS (ADDED) ----------------
def create_table():
    conn = sqlite3.connect("battery_data.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS battery (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            soc REAL,
            soh REAL,
            rul REAL,
            voltage REAL,
            current REAL,
            temp REAL,
            date_time TEXT
        )
    ''')
    conn.commit()
    conn.close()

def save_data(soc, soh, rul, voltage, current, temp):
    conn = sqlite3.connect("battery_data.db")
    c = conn.cursor()
    c.execute('''
        INSERT INTO battery (soc, soh, rul, voltage, current, temp, date_time)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (soc, soh, rul, voltage, current, temp, datetime.now()))
    conn.commit()
    conn.close()

def get_data():
    conn = sqlite3.connect("battery_data.db")
    df = pd.read_sql_query("SELECT * FROM battery", conn)
    conn.close()
    return df

create_table()
# -------------------------------------------------

# -------------------------------------------------
# Degradation Forecast Function
# -------------------------------------------------
def forecast_degradation(current_soh, current_cycle, cycles=800):

    future_cycles = np.arange(current_cycle, current_cycle + cycles)

    degradation_rate = 0.06

    predicted_soh = current_soh * np.exp(-degradation_rate * (future_cycles - current_cycle) / 100)
    predicted_soh = np.clip(predicted_soh, 0, 100)

    predicted_rul = predicted_soh - 80
    predicted_rul = np.clip(predicted_rul, 0, None)

    return future_cycles, predicted_soh, predicted_rul


# -------------------------------------------------
# AI Explanation Engine
# -------------------------------------------------
def ai_explanation(soc, soh, rul, temp_batt, temp_mosfet, temp_res, voltage, current):

    messages = []

    avg_temp = (temp_batt + temp_mosfet + temp_res) / 3

    if avg_temp > 70:
        messages.append("🔥 High thermal stress detected.")
    elif avg_temp > 50:
        messages.append("⚠ Moderate thermal stress detected.")
    else:
        messages.append("✅ Battery temperature within safe operating range.")

    if voltage > 9:
        messages.append("⚡ High charging voltage detected.")
    elif voltage < 6:
        messages.append("⚠ Low voltage detected.")
    else:
        messages.append("✅ Voltage operating within normal limits.")

    if current > 4:
        messages.append("⚡ High load current detected.")

    if soh < 60:
        messages.append("⚠ Battery health is degrading.")

    if soh < 40:
        messages.append("🚨 Battery health critical.")

    if rul < 100:
        messages.append("⏳ Remaining Useful Life is low.")

    return messages


# -------------------------------------------------
# AI Fault Detection System
# -------------------------------------------------
def detect_faults(voltage, current, temp_batt, temp_mosfet, temp_res, soh):

    faults = []

    avg_temp = (temp_batt + temp_mosfet + temp_res) / 3

    if avg_temp > 75:
        faults.append("🔥 Critical Temperature Detected")
    elif avg_temp > 60:
        faults.append("⚠ High Battery Temperature")

    if voltage > 9.2:
        faults.append("⚡ Overcharging Risk")

    if voltage < 5.5:
        faults.append("🔋 Deep Discharge Risk")

    if current > 4.5:
        faults.append("⚡ Excessive Current Load")

    if soh < 50:
        faults.append("🚨 Battery Health Critical")

    return faults


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="AI EV Battery Intelligence", layout="wide")


# -------------------------------------------------
# THEME
# -------------------------------------------------
st.markdown("""
<style>
.stApp {
background: linear-gradient(-45deg,#0f0c29,#302b63,#24243e,#000000);
background-size:400% 400%;
animation: gradientBG 15s ease infinite;
}

@keyframes gradientBG{
0%{background-position:0% 50%;}
50%{background-position:100% 50%;}
100%{background-position:0% 50%;}
}

h1{
text-align:center;
color:#00f5ff;
text-shadow:0 0 20px #00f5ff;
}
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------
# TITLE
# -------------------------------------------------
st.title("🔋 AI Powered EV Battery Intelligence System")
st.markdown("---")

# ---------------- SIDEBAR UI (ADDED) ----------------
st.sidebar.title("🔋 Battery Dashboard")
st.sidebar.markdown("### AI EV Monitoring System")
st.sidebar.info("Real-time Battery Intelligence & Analytics")

st.sidebar.markdown("---")
st.sidebar.write("Developed for Smart Battery Analysis")

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------
@st.cache_resource
def load_models():
    soc = joblib.load("models/soc_model.pkl")
    soh = joblib.load("models/soh_model.pkl")
    rul = joblib.load("models/rul_model.pkl")
    return soc, soh, rul

soc_model, soh_model, rul_model = load_models()


# -------------------------------------------------
# INPUT SECTION
# -------------------------------------------------
st.header("⚙ Battery Input Parameters")

col1, col2 = st.columns(2)

with col1:
    voltage_charger = st.slider("Voltage Charger (V)",5.0,9.5,7.5)
    voltage_load = st.slider("Voltage Load (V)",0.0,9.0,1.0)
    current_load = st.slider("Current Load (A)",0.0,5.0,1.0)
    mode = st.selectbox("Mode",[0,1])

with col2:
    temperature_battery = st.slider("Battery Temperature",20.0,80.0,35.0)
    temperature_mosfet = st.slider("MOSFET Temperature",20.0,90.0,40.0)
    temperature_resistor = st.slider("Resistor Temperature",20.0,90.0,38.0)
    mission_type = st.selectbox("Mission Type",[0,1,2])

cycle_index = st.slider("Battery Cycle Index",0,1000,100)

thermal_stress = (
temperature_battery +
temperature_mosfet +
temperature_resistor
) / 3

st.markdown("---")

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
if st.button("🚀 Analyze Battery Intelligence"):

    soc_input = pd.DataFrame([{
        "voltage_charger":voltage_charger,
        "voltage_load":voltage_load,
        "current_load":current_load,
        "temperature_battery":temperature_battery,
        "mode":mode
    }])

    soh_input = pd.DataFrame([{
        "cycle_index":cycle_index,
        "temperature_battery":temperature_battery,
        "temperature_mosfet":temperature_mosfet,
        "temperature_resistor":temperature_resistor,
        "mission_type":mission_type
    }])

    rul_input = pd.DataFrame([{
        "cycle_index":cycle_index,
        "thermal_stress":thermal_stress,
        "voltage_charger":voltage_charger
    }])

    soc = float(soc_model.predict(soc_input)[0])
    soh = float(soh_model.predict(soh_input)[0])
    rul = float(rul_model.predict(rul_input)[0])

    soc = max(0,min(100,soc))
    soh = max(0,min(100,soh))
    rul = max(0,rul)

    # ---------------- PREMIUM KPI DESIGN ----------------
    st.markdown("## 📊 Key Performance Indicators")

    k1, k2, k3 = st.columns(3)

    with k1:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg,#00f5ff,#008cff);
                    padding:20px;
                    border-radius:15px;
                    text-align:center;
                    box-shadow:0 0 15px #00f5ff;">
            <h4 style="color:white;">⚡ SOC</h4>
            <h2 style="color:white;">{soc:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg,#00ff95,#00c46a);
                    padding:20px;
                    border-radius:15px;
                    text-align:center;
                    box-shadow:0 0 15px #00ff95;">
            <h4 style="color:white;">🔋 SOH</h4>
            <h2 style="color:white;">{soh:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg,#ff4b5c,#ff1e40);
                    padding:20px;
                    border-radius:15px;
                    text-align:center;
                    box-shadow:0 0 15px #ff4b5c;">
            <h4 style="color:white;">⏳ RUL</h4>
            <h2 style="color:white;">{rul:.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    # ---------------- SAVE DATA ----------------
    save_data(soc, soh, rul, voltage_charger, current_load, temperature_battery)

    # ---------------- HISTORY ----------------
    st.markdown("## 📂 Battery Data History")
    st.dataframe(get_data())

    # ---------------- AI ANALYSIS ----------------
    st.markdown("## 🤖 AI Insights")
    for msg in ai_explanation(
        soc, soh, rul,
        temperature_battery,
        temperature_mosfet,
        temperature_resistor,
        voltage_charger,
        current_load):
        st.write(msg)

    # ---------------- FAULT DETECTION ----------------
    st.markdown("## ⚠ Fault Monitoring System")
    faults = detect_faults(
        voltage_charger,
        current_load,
        temperature_battery,
        temperature_mosfet,
        temperature_resistor,
        soh
    )

    if len(faults) == 0:
        st.success("✅ No faults detected.")
    else:
        for f in faults:
            st.error(f)

    # ---------------- DEGRADATION FORECAST ----------------
    st.markdown("## 📉 Battery Degradation Forecast")

    future_cycles, future_soh, future_rul = forecast_degradation(soh, cycle_index)

    failure_index = np.where(future_soh <= 80)[0]

    if len(failure_index) > 0:
        failure_cycle = future_cycles[failure_index[0]]
        remaining_cycles = failure_cycle - cycle_index
        st.info(f"🔋 Estimated Remaining Cycles: **{remaining_cycles} cycles**")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=future_cycles, y=future_soh, mode='lines', name='Predicted SOH'))
    fig.add_trace(go.Scatter(x=future_cycles, y=[80]*len(future_cycles), mode='lines', name='Threshold'))
    st.plotly_chart(fig, use_container_width=True)

    # ---------------- FINAL DASHBOARD ----------------
    st.markdown("## 📊 Advanced Analytics Dashboard")

    data = get_data()

    if not data.empty:
        data['date_time'] = pd.to_datetime(data['date_time'])

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("📈 SOH Trend")
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(x=data['date_time'], y=data['soh'], mode='lines+markers'))
            fig1.update_layout(template="plotly_dark", height=300)
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.subheader("⚡ Voltage vs SOC")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=data['voltage'], y=data['soc'], mode='markers'))
            fig2.update_layout(template="plotly_dark", height=300)
            st.plotly_chart(fig2, use_container_width=True)

        with col3:
            st.subheader("🌡 Temp vs SOH")
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=data['temp'], y=data['soh'], mode='markers'))
            fig3.update_layout(template="plotly_dark", height=300)
            st.plotly_chart(fig3, use_container_width=True)

    else:
        st.warning("No data available. Run predictions first.")