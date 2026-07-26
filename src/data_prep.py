#!/usr/bin/env python3
"""
Data preparation for Beijing PM2.5 AQI predictor.
Loads raw CSV, cleans, creates features, writes processed data.
Run: python src/data_prep.py (from repo root)
"""
import pandas as pd
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "beijing_pm25.csv"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = PROCESSED_DIR / "aqi_clean.csv"

def main():
    print(f"Loading raw data from {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)
    print(f"Raw shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Drop the index column
    if "No" in df.columns:
        df = df.drop(columns=["No"])

    # Create datetime column
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values("datetime").reset_index(drop=True)

    # Rename target
    df = df.rename(columns={"pm2.5": "pm25"})

    # Check missing values
    print(f"\nMissing values per column:")
    print(df.isnull().sum())

    # Target has NAs - drop those rows (can't train on missing target)
    before = len(df)
    df = df.dropna(subset=["pm25"])
    print(f"Dropped {before - len(df)} rows with missing PM2.5")

    # Features with missing values - impute
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            med = df[col].median()
            df[col] = df[col].fillna(med)
            print(f"  Imputed {col} with median={med:.3f}")

    # Create time-based features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Lag features for PM2.5 (1h, 3h, 6h, 24h)
    for lag in [1, 3, 6, 24]:
        df[f"pm25_lag_{lag}h"] = df["pm25"].shift(lag)

    # Rolling stats (24h window)
    df["pm25_roll_mean_24h"] = df["pm25"].rolling(24, min_periods=1).mean()
    df["pm25_roll_std_24h"] = df["pm25"].rolling(24, min_periods=1).std().fillna(0)

    # Drop rows where lag features created NaN (first 24 rows)
    before = len(df)
    df = df.dropna(subset=[c for c in df.columns if "lag_" in c])
    print(f"Dropped {before - len(df)} rows with NaN lag features")

    # Encode wind direction
    df["cbwd"] = df["cbwd"].astype("category")
    df["cbwd_code"] = df["cbwd"].cat.codes

    # Select final features (drop original datetime components, keep engineered)
    drop_cols = ["year", "month", "day", "hour", "datetime", "cbwd"]
    df = df.drop(columns=["cbwd", "datetime"], errors="ignore")
    feature_cols = [c for c in df.columns if c not in drop_cols + ["pm25"]]
    target_col = "pm25"

    print(f"\nFinal shape: {df.shape}")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Target: {target_col}")
    print(f"\nTarget stats:\n{df[target_col].describe()}")

    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved cleaned data to {OUT_PATH}")

if __name__ == "__main__":
    main()
