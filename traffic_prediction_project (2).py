"""
╔══════════════════════════════════════════════════════════════════════╗
║     INNOVEXA CATALYST - TRAFFIC DEMAND PREDICTION SYSTEM           ║
║     Using LightGBM & XGBoost with Ensemble Learning               ║
║     Complete ML Project | Smart City Dataset (120,000+ Records)    ║
╚══════════════════════════════════════════════════════════════════════╝

HOW TO RUN:
  Step 1 — Train models:   python traffic_prediction_project.py
  Step 2 — Launch app:     streamlit run streamlit_app.py

INSTALL REQUIREMENTS:
  pip install pandas numpy scikit-learn lightgbm xgboost matplotlib seaborn streamlit joblib
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# STEP 1: GENERATE SYNTHETIC SMART CITY DATASET
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 1: GENERATING SMART CITY TRAFFIC DATASET (120,000 Records)")
print("="*65)

def generate_dataset(n=120000):
    """
    Generates a realistic synthetic Smart City Traffic Dataset
    with 15+ features and a traffic demand target variable.
    """
    np.random.seed(42)

    geohashes = [f"GH{i:04d}" for i in range(1, 201)]
    road_types = ["Highway", "Main Road", "City Road", "Lane"]
    weather_list = ["Clear", "Cloudy", "Rainy", "Foggy", "Stormy"]
    landmarks = ["School", "Hospital", "Mall", "Park", "Office Zone", "Station"]
    event_types = ["No Event", "Festival", "Sports", "Concert", "Strike"]

    timestamps = pd.date_range("2022-01-01", periods=n, freq="5min")

    df = pd.DataFrame()
    df["Timestamp"] = timestamps
    df["Geohash_Location"] = np.random.choice(geohashes, n)
    df["Day_of_Week"] = df["Timestamp"].dt.dayofweek          # 0=Mon
    df["Hour"] = df["Timestamp"].dt.hour
    df["Road_Type"] = np.random.choice(road_types, n, p=[0.3, 0.35, 0.25, 0.1])
    df["Number_of_Lanes"] = np.random.choice([1, 2, 3, 4, 6], n, p=[0.1, 0.3, 0.3, 0.2, 0.1])
    df["Traffic_Signals"] = np.random.choice([0, 1], n, p=[0.4, 0.6])
    df["Large_Vehicles_Count"] = np.random.randint(0, 40, n)
    df["Temperature"] = np.random.uniform(10, 45, n).round(1)
    df["Humidity"] = np.random.uniform(20, 95, n).round(1)
    df["Rainfall"] = np.random.choice([0]*7 + [1]*2 + [2], n)
    df["Weather_Conditions"] = np.random.choice(weather_list, n, p=[0.4, 0.25, 0.2, 0.1, 0.05])
    df["Nearby_Landmarks"] = np.random.choice(landmarks, n)
    df["Event_Indicator"] = np.random.choice(event_types, n, p=[0.7, 0.1, 0.08, 0.07, 0.05])

    # Realistic traffic demand formula
    base_traffic = 1000

    # Hour pattern (rush hours at 8-10 and 17-20)
    hour_factor = np.where(
        (df["Hour"].between(8, 10)) | (df["Hour"].between(17, 20)), 2.2,
        np.where(df["Hour"].between(0, 5), 0.3, 1.0)
    )

    # Weekend reduces traffic
    day_factor = np.where(df["Day_of_Week"] >= 5, 0.65, 1.0)

    # Road type multiplier
    road_map = {"Highway": 2.5, "Main Road": 1.6, "City Road": 1.1, "Lane": 0.6}
    road_factor = df["Road_Type"].map(road_map)

    # Weather reduces traffic
    weather_map = {"Clear": 1.0, "Cloudy": 0.95, "Rainy": 0.75, "Foggy": 0.65, "Stormy": 0.4}
    weather_factor = df["Weather_Conditions"].map(weather_map)

    # Events boost traffic
    event_map = {"No Event": 1.0, "Festival": 1.5, "Sports": 1.4, "Concert": 1.3, "Strike": 0.7}
    event_factor = df["Event_Indicator"].map(event_map)

    # Lane multiplier
    lane_factor = df["Number_of_Lanes"] * 0.3 + 0.4

    noise = np.random.normal(0, 120, n)

    df["Traffic_Demand"] = (
        base_traffic * hour_factor * day_factor * road_factor *
        weather_factor * event_factor * lane_factor + noise
    ).clip(50, 8000).round(0).astype(int)

    return df

df = generate_dataset(120000)
print(f"  ✅ Dataset created: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  📊 Traffic Demand — Min: {df['Traffic_Demand'].min()}, "
      f"Max: {df['Traffic_Demand'].max()}, "
      f"Mean: {df['Traffic_Demand'].mean():.0f}")
df.to_csv("data/traffic_dataset.csv", index=False)
print("  💾 Saved to data/traffic_dataset.csv")


# ─────────────────────────────────────────────
# STEP 2: DATA COLLECTION & ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 2: DATA COLLECTION & ANALYSIS (EDA)")
print("="*65)

print("\n  [Dataset Info]")
print(f"  Shape       : {df.shape}")
print(f"  Null Values : {df.isnull().sum().sum()}")
print(f"  Duplicates  : {df.duplicated().sum()}")

print("\n  [Descriptive Statistics — Traffic Demand]")
print(df["Traffic_Demand"].describe().to_string())

print("\n  [Correlation with Traffic Demand (numeric features)]")
corr = df[["Hour", "Day_of_Week", "Number_of_Lanes", "Temperature",
           "Humidity", "Rainfall", "Large_Vehicles_Count", "Traffic_Demand"]].corr()
print(corr["Traffic_Demand"].drop("Traffic_Demand").sort_values(ascending=False).to_string())

# Outlier detection (IQR)
Q1 = df["Traffic_Demand"].quantile(0.25)
Q3 = df["Traffic_Demand"].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df["Traffic_Demand"] < Q1 - 1.5*IQR) | (df["Traffic_Demand"] > Q3 + 1.5*IQR)]
print(f"\n  [Outliers Detected] : {len(outliers):,} records ({len(outliers)/len(df)*100:.1f}%)")


# ─────────────────────────────────────────────
# STEP 3: DATA PREPROCESSING
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 3: DATA PREPROCESSING")
print("="*65)

df_clean = df.copy()

# Drop timestamp (we'll use extracted features instead)
df_clean.drop(columns=["Timestamp"], inplace=True)

# Encode categorical columns
label_encoders = {}
cat_cols = ["Geohash_Location", "Road_Type", "Weather_Conditions", "Nearby_Landmarks", "Event_Indicator"]

for col in cat_cols:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col])
    label_encoders[col] = le
    print(f"  ✅ Label Encoded: {col} ({le.classes_.shape[0]} classes)")

# Scale numeric features
scaler = StandardScaler()
numeric_cols = ["Temperature", "Humidity", "Rainfall", "Large_Vehicles_Count"]
df_clean[numeric_cols] = scaler.fit_transform(df_clean[numeric_cols])
print(f"\n  ✅ Scaled Numeric Features: {numeric_cols}")


# ─────────────────────────────────────────────
# STEP 4: FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 4: FEATURE ENGINEERING")
print("="*65)

# Peak Hour Flag (8–10 AM, 5–8 PM)
df_clean["Peak_Hour_Flag"] = df_clean["Hour"].apply(
    lambda h: 1 if (8 <= h <= 10 or 17 <= h <= 20) else 0
)

# Weekend Flag
df_clean["Weekend_Flag"] = df_clean["Day_of_Week"].apply(lambda d: 1 if d >= 5 else 0)

# Rush Hour Indicator (stricter: 8-9 AM, 5-6 PM)
df_clean["Rush_Hour_Indicator"] = df_clean["Hour"].apply(
    lambda h: 1 if h in [8, 9, 17, 18] else 0
)

# Traffic Density Score (based on lanes & large vehicles)
df_clean["Traffic_Density_Score"] = (
    df_clean["Number_of_Lanes"] * 1.5 + df_clean["Large_Vehicles_Count"]
).round(2)

# Weather Impact Score (0–10, lower = worse weather)
weather_scores = {col: 0 for col in range(len(label_encoders["Weather_Conditions"].classes_))}
weather_order = {"Clear": 10, "Cloudy": 8, "Rainy": 5, "Foggy": 4, "Stormy": 2}
for name, score in weather_order.items():
    idx = list(label_encoders["Weather_Conditions"].classes_).index(name)
    weather_scores[idx] = score
df_clean["Weather_Impact_Score"] = df_clean["Weather_Conditions"].map(weather_scores)

# Time of Day Category (0=Night, 1=Morning, 2=Afternoon, 3=Evening)
def time_category(h):
    if h <= 5: return 0   # Night
    elif h <= 11: return 1  # Morning
    elif h <= 16: return 2  # Afternoon
    elif h <= 20: return 3  # Evening
    else: return 0          # Night again
df_clean["Time_Category"] = df_clean["Hour"].apply(time_category)

print("  ✅ Peak_Hour_Flag        — Rush hour indicator (8-10am, 5-8pm)")
print("  ✅ Weekend_Flag          — 1 if Saturday/Sunday")
print("  ✅ Rush_Hour_Indicator   — Strict peak hours (8-9am, 5-6pm)")
print("  ✅ Traffic_Density_Score — Lanes × 1.5 + Large Vehicles")
print("  ✅ Weather_Impact_Score  — Clear=10, Stormy=2 scale")
print("  ✅ Time_Category         — Night/Morning/Afternoon/Evening")
print(f"\n  Total Features: {df_clean.shape[1]-1}")


# ─────────────────────────────────────────────
# STEP 5: MODEL TRAINING
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 5: MODEL TRAINING")
print("="*65)

X = df_clean.drop(columns=["Traffic_Demand"])
y = df_clean["Traffic_Demand"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"  Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")

feature_names = X.columns.tolist()

# ── Random Forest ──────────────────────────────
print("\n  [1/3] Training Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    n_jobs=-1,
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_mae = mean_absolute_error(y_test, rf_pred)
print(f"  ✅ Random Forest  → R²: {rf_r2:.4f} | RMSE: {rf_rmse:.2f} | MAE: {rf_mae:.2f}")

# ── XGBoost ────────────────────────────────────
print("\n  [2/3] Training XGBoost...")
xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
xgb_pred = xgb_model.predict(X_test)
xgb_r2 = r2_score(y_test, xgb_pred)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
xgb_mae = mean_absolute_error(y_test, xgb_pred)
print(f"  ✅ XGBoost        → R²: {xgb_r2:.4f} | RMSE: {xgb_rmse:.2f} | MAE: {xgb_mae:.2f}")

# ── LightGBM ───────────────────────────────────
print("\n  [3/3] Training LightGBM...")
lgbm_model = LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    verbose=-1
)
lgbm_model.fit(X_train, y_train, eval_set=[(X_test, y_test)])
lgbm_pred = lgbm_model.predict(X_test)
lgbm_r2 = r2_score(y_test, lgbm_pred)
lgbm_rmse = np.sqrt(mean_squared_error(y_test, lgbm_pred))
lgbm_mae = mean_absolute_error(y_test, lgbm_pred)
print(f"  ✅ LightGBM       → R²: {lgbm_r2:.4f} | RMSE: {lgbm_rmse:.2f} | MAE: {lgbm_mae:.2f}")


# ─────────────────────────────────────────────
# STEP 6: ENSEMBLE MODEL (55% LGBM + 45% XGB)
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 6: ENSEMBLE LEARNING (55% LightGBM + 45% XGBoost)")
print("="*65)

ensemble_pred = 0.55 * lgbm_pred + 0.45 * xgb_pred
ens_r2   = r2_score(y_test, ensemble_pred)
ens_rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
ens_mae  = mean_absolute_error(y_test, ensemble_pred)
ens_mape = np.mean(np.abs((y_test - ensemble_pred) / y_test)) * 100

print(f"\n  ⭐ Ensemble Model → R²  : {ens_r2:.4f}  ({ens_r2*100:.2f}%)")
print(f"                    RMSE : {ens_rmse:.2f}")
print(f"                    MAE  : {ens_mae:.2f}")
print(f"                    MAPE : {ens_mape:.2f}%")

print("\n  ┌─────────────────────┬──────────┬──────────┬──────────┐")
print("  │ Model               │  R²      │  RMSE    │  MAE     │")
print("  ├─────────────────────┼──────────┼──────────┼──────────┤")
print(f"  │ Random Forest       │ {rf_r2:.4f}  │ {rf_rmse:8.2f} │ {rf_mae:8.2f} │")
print(f"  │ XGBoost             │ {xgb_r2:.4f}  │ {xgb_rmse:8.2f} │ {xgb_mae:8.2f} │")
print(f"  │ LightGBM            │ {lgbm_r2:.4f}  │ {lgbm_rmse:8.2f} │ {lgbm_mae:8.2f} │")
print(f"  │ ★ Ensemble (Final)  │ {ens_r2:.4f}  │ {ens_rmse:8.2f} │ {ens_mae:8.2f} │")
print("  └─────────────────────┴──────────┴──────────┴──────────┘")


# ─────────────────────────────────────────────
# STEP 7: VISUALIZATIONS (6 PLOTS)
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 7: GENERATING VISUALIZATIONS")
print("="*65)

plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(22, 16))
fig.suptitle("Innovexa Catalyst — Traffic Demand Prediction | Analysis Dashboard",
             fontsize=18, fontweight="bold", y=0.98, color="#1a1a2e")

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.35)

# ── Plot 1: Traffic Demand Distribution ──────
ax1 = fig.add_subplot(gs[0, 0])
sample = df["Traffic_Demand"].sample(5000, random_state=42)
ax1.hist(sample, bins=60, color="#4361ee", edgecolor="white", alpha=0.85)
ax1.axvline(sample.mean(), color="#e63946", linestyle="--", linewidth=2, label=f"Mean: {sample.mean():.0f}")
ax1.set_title("Traffic Demand Distribution", fontweight="bold", fontsize=12)
ax1.set_xlabel("Vehicles / Hour")
ax1.set_ylabel("Frequency")
ax1.legend(fontsize=10)

# ── Plot 2: Hourly Traffic Pattern ───────────
ax2 = fig.add_subplot(gs[0, 1])
hourly = df.groupby("Hour")["Traffic_Demand"].agg(["mean", "std"]).reset_index()
ax2.plot(hourly["Hour"], hourly["mean"], color="#4361ee", linewidth=2.5, marker="o", markersize=4, label="Avg Demand")
ax2.fill_between(hourly["Hour"],
                 hourly["mean"] - hourly["std"],
                 hourly["mean"] + hourly["std"],
                 alpha=0.2, color="#4361ee", label="±1 Std Dev")
ax2.set_title("Hourly Traffic Pattern", fontweight="bold", fontsize=12)
ax2.set_xlabel("Hour of Day")
ax2.set_ylabel("Avg Traffic Demand")
ax2.set_xticks(range(0, 24, 2))
ax2.legend(fontsize=9)

# ── Plot 3: Weather Impact on Traffic ────────
ax3 = fig.add_subplot(gs[0, 2])
weather_traffic = df.groupby("Weather_Conditions")["Traffic_Demand"].mean().sort_values(ascending=False)
colors = ["#4361ee", "#3a86ff", "#8338ec", "#fb5607", "#ff006e"]
bars = ax3.bar(weather_traffic.index, weather_traffic.values, color=colors, edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, weather_traffic.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
             f'{val:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax3.set_title("Weather Impact on Traffic", fontweight="bold", fontsize=12)
ax3.set_xlabel("Weather Condition")
ax3.set_ylabel("Avg Traffic Demand")
ax3.tick_params(axis='x', rotation=15)

# ── Plot 4: Correlation Heatmap ───────────────
ax4 = fig.add_subplot(gs[1, 0])
corr_cols = ["Hour", "Day_of_Week", "Number_of_Lanes", "Temperature",
             "Peak_Hour_Flag", "Weekend_Flag", "Traffic_Density_Score", "Traffic_Demand"]
corr_matrix = df_clean[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax4, linewidths=0.5, annot_kws={"size": 7},
            cbar_kws={"shrink": 0.8})
ax4.set_title("Correlation Heatmap", fontweight="bold", fontsize=12)
ax4.tick_params(axis='x', rotation=45, labelsize=8)
ax4.tick_params(axis='y', rotation=0, labelsize=8)

# ── Plot 5: Feature Importance (LightGBM) ────
ax5 = fig.add_subplot(gs[1, 1])
feat_imp = pd.Series(lgbm_model.feature_importances_, index=feature_names)
top_feats = feat_imp.sort_values(ascending=True).tail(12)
bars = ax5.barh(top_feats.index, top_feats.values, color="#4361ee", edgecolor="white")
ax5.set_title("Feature Importance (LightGBM)", fontweight="bold", fontsize=12)
ax5.set_xlabel("Importance Score")
for bar in bars:
    ax5.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f'{bar.get_width():.0f}', va='center', fontsize=8)

# ── Plot 6: Actual vs Predicted ───────────────
ax6 = fig.add_subplot(gs[1, 2])
sample_idx = np.random.choice(len(y_test), 1500, replace=False)
y_sample = y_test.values[sample_idx]
p_sample = ensemble_pred[sample_idx]
ax6.scatter(y_sample, p_sample, alpha=0.35, color="#4361ee", s=12, label="Predictions")
min_val, max_val = y_test.min(), y_test.max()
ax6.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label="Perfect Prediction")
ax6.set_title(f"Actual vs Predicted (Ensemble R²={ens_r2:.4f})", fontweight="bold", fontsize=12)
ax6.set_xlabel("Actual Traffic Demand")
ax6.set_ylabel("Predicted Traffic Demand")
ax6.legend(fontsize=9)

plt.savefig("data/analysis_dashboard.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.close()
print("  ✅ Dashboard saved: data/analysis_dashboard.png")


# ─────────────────────────────────────────────
# STEP 8: SAVE MODELS
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  STEP 8: SAVING TRAINED MODELS")
print("="*65)

os.makedirs("models", exist_ok=True)
joblib.dump(rf_model,   "models/random_forest.pkl")
joblib.dump(xgb_model,  "models/xgboost_model.pkl")
joblib.dump(lgbm_model, "models/lightgbm_model.pkl")
joblib.dump(scaler,     "models/scaler.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")
joblib.dump(feature_names,  "models/feature_names.pkl")

print("  ✅ models/random_forest.pkl")
print("  ✅ models/xgboost_model.pkl")
print("  ✅ models/lightgbm_model.pkl")
print("  ✅ models/scaler.pkl")
print("  ✅ models/label_encoders.pkl")
print("  ✅ models/feature_names.pkl")


# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("  ✅ PROJECT PIPELINE COMPLETE!")
print("="*65)
print(f"""
  📊 Dataset        : 120,000 records | 15+ features
  🔧 Features Made  : 6 engineered features
  🤖 Models Trained : Random Forest, XGBoost, LightGBM

  Model Results (Test Set):
  ─────────────────────────────────────────────
  Random Forest  → R²: {rf_r2*100:.2f}%
  XGBoost        → R²: {xgb_r2*100:.2f}%
  LightGBM       → R²: {lgbm_r2*100:.2f}%
  ★ Ensemble     → R²: {ens_r2*100:.2f}%  ← Best!
  ─────────────────────────────────────────────

  📁 Files Generated:
     data/traffic_dataset.csv
     data/analysis_dashboard.png
     models/*.pkl

  🚀 Launch Web App:
     streamlit run streamlit_app.py
""")
