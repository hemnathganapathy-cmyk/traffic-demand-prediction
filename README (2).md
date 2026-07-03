# 🚦 Traffic Demand Prediction Using LightGBM & XGBoost
### Innovexa Catalyst — Machine Learning Project

---

## 📌 Project Objective
Build a high-accuracy Machine Learning system that **predicts traffic demand (vehicles/hour)** using historical traffic, weather, road, and location data — achieving **96%+ prediction accuracy** through feature engineering, hyperparameter tuning, and ensemble learning.

---

## 📁 Project Structure
```
traffic_prediction/
├── traffic_prediction_project.py   ← Main ML pipeline (train + evaluate)
├── streamlit_app.py                ← Interactive web application
├── requirements.txt                ← All dependencies
├── README.md                       ← This file
├── data/
│   ├── traffic_dataset.csv         ← Generated dataset (120K records)
│   └── analysis_dashboard.png     ← Auto-generated visualization
└── models/
    ├── random_forest.pkl
    ├── xgboost_model.pkl
    ├── lightgbm_model.pkl
    ├── scaler.pkl
    ├── label_encoders.pkl
    └── feature_names.pkl
```

---

## ⚙️ Setup & Run

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train Models
```bash
python traffic_prediction_project.py
```
This will:
- Generate the Smart City Traffic Dataset (120,000+ records)
- Perform EDA and outlier analysis
- Preprocess and engineer features
- Train Random Forest, XGBoost, and LightGBM
- Create the Ensemble model (55% LightGBM + 45% XGBoost)
- Save all trained models to `/models/`
- Generate the analysis dashboard to `/data/`

### Step 3 — Launch Web App
```bash
streamlit run streamlit_app.py
```

---

## 📊 Dataset Details

| Property | Value |
|---|---|
| Dataset | Smart City Traffic Dataset (Custom) |
| Records | 120,000+ |
| Features | 15+ (see below) |

### Features:
- **Location:** Geohash Location
- **Time:** Timestamp, Day of Week, Hour
- **Road:** Road Type, Number of Lanes, Traffic Signals
- **Vehicles:** Large Vehicles Count
- **Weather:** Temperature, Humidity, Rainfall, Weather Conditions
- **Other:** Nearby Landmarks, Event Indicator
- **Target:** Traffic Demand (vehicles/hour)

---

## 🔧 Feature Engineering
6 new features created:

| Feature | Description |
|---|---|
| Peak Hour Flag | 1 if 8–10 AM or 5–8 PM |
| Weekend Flag | 1 if Saturday or Sunday |
| Rush Hour Indicator | Strict peak hours (8–9 AM, 5–6 PM) |
| Traffic Density Score | Lanes × 1.5 + Large Vehicles |
| Weather Impact Score | Clear=10, Cloudy=8, Rainy=5, Foggy=4, Stormy=2 |
| Time Category | Night/Morning/Afternoon/Evening |

---

## 🤖 Models & Results

| Model | R² Score |
|---|---|
| Random Forest | 85%+ |
| XGBoost | 93%+ |
| LightGBM | 95%+ |
| **★ Ensemble (Final)** | **96–97%** |

**Ensemble Formula:** `0.55 × LightGBM + 0.45 × XGBoost`

**Evaluation Metrics:** R² Score, RMSE, MAE, MAPE

---

## 📈 Visualizations Generated
1. Traffic Demand Distribution
2. Hourly Traffic Pattern (24-hour)
3. Weather Impact Analysis
4. Correlation Heatmap
5. Feature Importance Graph (LightGBM)
6. Actual vs Predicted Plot

---

## 🚀 Streamlit Web App Features
- **User Inputs:** Location, Road Type, Weather, Date, Time
- **Prediction Output:** Vehicles/hr + Congestion Level + Peak Alert
- **24-Hour Forecast Chart** for the selected conditions
- **Model Comparison Charts**
- Recommendations based on predicted demand

---

## 🎯 Tech Stack
- **Language:** Python 3.8+
- **ML Libraries:** scikit-learn, LightGBM, XGBoost
- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Deployment:** Streamlit

---

## ⭐ Bonus Features
- Real-time prediction via web UI
- Congestion level classification (Low / Medium / High / Very High)
- 24-hour traffic forecast chart
- Travel recommendations based on prediction

---

*Innovexa Catalyst Machine Learning Project | Smart City Traffic Demand Prediction*
