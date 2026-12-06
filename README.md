# 🔋 AI-Driven Intelligent Battery Management System for Electric Vehicles

An intelligent Machine Learning-based Battery Management System (BMS) designed to monitor, analyze, and predict the performance, health, and remaining lifespan of Electric Vehicle (EV) batteries.

The system uses Machine Learning models to estimate State of Charge (SOC), State of Health (SOH), and Remaining Useful Life (RUL), helping improve battery reliability, safety, and performance.

## 🚀 Project Overview

Electric vehicle batteries experience degradation over time due to charging cycles, temperature variations, current fluctuations, and operating conditions.

This project addresses these challenges through an AI-powered battery intelligence system that combines predictive analytics, battery monitoring, fault detection, and interactive visualization.

The system uses the NASA Lithium-Ion Battery Dataset for model development and evaluation.

## ✨ Key Features

- **State of Charge (SOC) Prediction:** Estimates the remaining battery charge.
- **State of Health (SOH) Prediction:** Evaluates battery health and degradation.
- **Remaining Useful Life (RUL) Prediction:** Estimates the battery's remaining useful lifespan.
- **Intelligent Fault Detection:** Identifies abnormal battery operating conditions.
- **Thermal Risk Monitoring:** Evaluates battery temperature and thermal stress.
- **Battery Degradation Forecasting:** Visualizes estimated battery health degradation.
- **Interactive Dashboard:** Displays battery parameters, predictions, and analytics.
- **Data Storage:** Stores battery monitoring records using SQLite.
- **AI-Based Explanations:** Provides understandable insights into battery operating conditions.

## 🧠 Machine Learning Approach

The project uses Machine Learning techniques, including Random Forest-based predictive modeling, to estimate battery performance indicators.

| Prediction | Description           |
| ---------- | --------------------- |
| SOC        | State of Charge       |
| SOH        | State of Health       |
| RUL        | Remaining Useful Life |

### Dataset

**NASA Lithium-Ion Battery Dataset**

The dataset provides battery cycling and degradation information used for battery analysis, feature engineering, model development, and evaluation.

## 🏗️ System Architecture

The proposed system follows an AI-driven battery monitoring architecture:

1. **Data Acquisition:** Collect battery operating and sensor parameters.
2. **Data Preprocessing:** Clean and prepare battery data.
3. **Feature Engineering:** Extract relevant features for prediction.
4. **AI-Based Prediction:** Predict SOC, SOH, and RUL.
5. **Thermal Risk Evaluation:** Analyze temperature and operating conditions.
6. **Intelligent Decision Support:** Identify abnormal conditions and generate alerts.
7. **Visualization:** Display predictions and battery analytics through an interactive dashboard.

## 🛠️ Technology Stack

| Category             | Technologies                     |
| -------------------- | -------------------------------- |
| Programming Language | Python                           |
| Machine Learning     | Scikit-learn, Random Forest      |
| Data Processing      | Pandas, NumPy                    |
| Visualization        | Plotly                           |
| Dashboard            | Streamlit                        |
| Model Serialization  | Joblib                           |
| Database             | SQLite                           |
| Dataset              | NASA Lithium-Ion Battery Dataset |
| Architecture Design  | Draw.io                          |
| Version Control      | Git & GitHub                     |

## 📂 Project Structure

```text
AI-BMS-for-EVs/
│
├── models/
│   ├── soc_model.pkl
│   ├── soh_model.pkl
│   └── rul_model.pkl
│
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── soc_model.py
│   ├── soh_model.py
│   └── rul_model.py
│
├── app.py
├── main.py
├── predict.py
├── data_loader2.py
├── data_understanding.py
│
├── battery_data.db
├── architecture_diagram.md
├── architecture_diagram.drawio.xml
├── product_backlog.xlsx
├── test_voice.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/konduriprudhvikumar/AI-BMS-for-EVs.git
```

### 2. Navigate to the project directory

```bash
cd AI-BMS-for-EVs
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn joblib plotly
```

### 6. Run the application

```bash
streamlit run app.py
```

The application should open in your browser at:

```text
http://localhost:8501
```

**Note:** The application expects the trained model files in the `models/` directory. Use compatible model dependencies and feature inputs when loading or retraining them.

## 📊 Expected Outcomes

- Intelligent estimation of EV battery charge and health.
- Early identification of abnormal battery operating conditions.
- Predictive insights into battery degradation.
- Improved understanding of battery performance and lifespan.
- Interactive monitoring and visualization of battery parameters.

## 🔮 Future Enhancements

- Real-time battery sensor integration.
- IoT-based battery monitoring.
- Deep Learning-based battery degradation prediction.
- Advanced anomaly detection.
- Cloud-based battery monitoring and analytics.
- Mobile application integration.
- Improved thermal runaway risk prediction.

## 🎯 Applications

- Electric Vehicle Battery Monitoring.
- Battery Health Management.
- Predictive Maintenance.
- EV Fleet Management.
- Lithium-Ion Battery Research.

## 👨‍💻 Author

**Konduri Prudhvi Kumar**

B.Tech – Computer Science and Engineering (Artificial Intelligence & Machine Learning)

SRM Institute of Science and Technology

GitHub: https://github.com/konduriprudhvikumar

## 📜 License

This project is developed for academic and research purposes.

---

⭐ If you find this project interesting, consider giving the repository a star!
