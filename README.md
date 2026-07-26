# 🌫️ Beijing PM2.5 AQI Predictor

Time-series regression to predict hourly PM2.5 concentration (µg/m³) from meteorological data, with a Telegram alert stub for high-pollution events.

**Best Model: GradientBoostingRegressor** — Test R² = **0.951**, MAE = **11.6 µg/m³**

---

## 📊 Problem Statement

Air quality forecasting enables public health alerts, traffic management, and personal exposure reduction. This project predicts hourly PM2.5 in Beijing using:

- **Meteorology**: Temperature, dew point, pressure, wind direction/speed, precipitation
- **Temporal**: Hour-of-day, day-of-week, month cyclical encodings
- **Autoregressive**: Lag features (1h, 3h, 6h, 24h) + 24h rolling statistics

---

## 📦 Dataset

| Property | Value |
|----------|-------|
| **Source** | UCI Machine Learning Repository — Beijing PM2.5 Data |
| **URL** | `https://archive.ics.uci.edu/ml/machine-learning-databases/00381/PRSA_data_2010.1.1-2014.12.31.csv` |
| **Retrieved** | 2026-07-27 |
| **License** | UCI citation request (academic/non-commercial) |
| **Citation** | Liang X et al., *Proc. R. Soc. A* 2015 |
| **Rows** | 43,824 hourly records (2010-01-01 to 2014-12-31) |
| **Features** | 12 raw → 24 engineered (after cleaning & feature engineering) |

**Key Columns:**
- `pm25` — **Target**: PM2.5 concentration (µg/m³)
- `TEMP`, `DEWP`, `PRES` — Temperature, dew point, pressure
- `cbwd` — Wind direction (categorical: NW, NE, SE, SW, cv)
- `Iws`, `Is`, `Ir` — Wind speed, snow hours, rain hours

---

## 🔬 Approach

1. **Data Preparation** (`src/data_prep.py`)
   - Parse datetime, handle missing PM2.5 (drop), impute numeric NaNs with median
   - Cyclical time encodings (sin/cos for hour/month)
   - Lag features: t-1h, t-3h, t-6h, t-24h
   - Rolling stats: 24h mean/std
   - Output: `data/processed/aqi_clean.csv`

2. **Modeling** (`src/train.py`)
   - Preprocessing: StandardScale numerics (categorical already encoded)
   - **Temporal split**: Last 20% by time (no random shuffle — prevents leakage)
   - Test split saved to `data/processed/test.csv` for reproducible evaluation
   - Three models compared:
     - **Ridge** (linear baseline)
     - **RandomForestRegressor** (200 trees, depth=15)
     - **GradientBoostingRegressor** (200 trees, depth=5, lr=0.1)
   - Best model by test R² saved to `models/best_model.joblib`

3. **Evaluation** (`src/evaluate.py`)
   - Test-set metrics + 3-fold CV on full data
   - Figures: Predicted vs Actual, Feature Importance (top 20), SHAP summary
   - Results written to `reports/results.md`

---

## 📈 Results

| Model | R² | MAE (µg/m³) | RMSE (µg/m³) |
|-------|-----|-------------|--------------|
| **GradientBoosting** | **0.9511** | **11.65** | **20.86** |
| RandomForest | 0.9490 | 11.88 | 21.30 |
| Ridge | 0.9490 | 11.88 | 21.29 |

**Cross-Validation (3-fold):** R² = 0.934 ± 0.009

---

## 🗂 Project Structure

```
aqi-predictor-telegram-alerts/
├── data/
│   ├── raw/
│   │   └── beijing_pm25.csv              # Original download (gitignored if large)
│   ├── processed/
│   │   ├── aqi_clean.csv                 # Cleaned + engineered features
│   │   └── test.csv                      # Held-out temporal test split
│   └── SOURCES.md                        # Data provenance
├── models/
│   └── best_model.joblib                 # Trained pipeline (gitignored)
├── reports/
│   ├── figures/
│   │   ├── pred_vs_actual.png
│   │   ├── feature_importance.png
│   │   └── shap_summary.png
│   ├── model_comparison.json
│   └── results.md
├── src/
│   ├── data_prep.py
│   ├── train.py
│   └── evaluate.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Clone and enter repo
git clone https://github.com/thanvish21/aqi-predictor-telegram-alerts.git
cd aqi-predictor-telegram-alerts

# 2. Create venv and install deps
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the full pipeline
python src/data_prep.py
python src/train.py
python src/evaluate.py

# 4. View results
cat reports/results.md
ls reports/figures/
```

---

## 🔔 Telegram Alerts (Stub)

A minimal `src/alerts.py` is included for sending Telegram notifications when predicted PM2.5 exceeds a threshold (e.g., 150 µg/m³ = "Very Unhealthy").

```python
# src/alerts.py (example usage)
import os
from alerts import send_alert

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")  # Set in env, never commit
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

send_alert("⚠️ High PM2.5 predicted: 180 µg/m³ at 2026-07-28 08:00", BOT_TOKEN, CHAT_ID)
```

**No real credentials are committed.** Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` as environment variables at deploy time.

---

## 💡 Key Insights

1. **Gradient Boosting slightly outperforms Random Forest**, suggesting sequential boosting captures residual patterns in PM2.5 dynamics better.

2. **Lag features dominate importance** — The top predictors are all recent PM2.5 values (t-1h, t-3h, t-6h, t-24h) and 24h rolling statistics. This reflects strong temporal autocorrelation in air pollution.

3. **Meteorology provides marginal lift** — Temperature, pressure, wind speed/direction appear in the top 20 but with much lower importance than autoregressive features.

4. **Excellent generalization** — CV R² (0.934 ± 0.009) is very close to test R² (0.951), indicating the temporal split did not introduce leakage and the model captures persistent patterns.

---

## 📄 License

MIT License (standard).

---

## 🙋 Author

Thanvish — Data Science Portfolio Project
