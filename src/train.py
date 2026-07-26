#!/usr/bin/env python3
"""
Training pipeline for Beijing PM2.5 AQI predictor.
Loads cleaned data, trains multiple models, compares, saves best.
Run: python src/train.py (from repo root)
"""
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "processed" / "aqi_clean.csv"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
TEST_PATH = REPO_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.json"

RANDOM_STATE = 42

def main():
    print("Loading cleaned data...")
    df = pd.read_csv(DATA_PATH)
    print(f"Data shape: {df.shape}")

    target_col = "pm25"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Identify column types
    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    # Exclude non-feature columns
    cat_cols = [c for c in cat_cols if c not in ["datetime"]]
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    print(f"Categorical: {cat_cols}")
    print(f"Numeric: {num_cols}")

    # Temporal split (not random) - last 20% by time
    # Since data is sorted by datetime, we can just take the last 20%
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    print(f"Train: {len(X_train)}, Test: {len(X_test)} (temporal split)")

    # Save test split
    test_df = X_test.copy()
    test_df[target_col] = y_test
    test_df.to_csv(TEST_PATH, index=False)
    print(f"Saved test split to {TEST_PATH}")

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", "passthrough", cat_cols),  # cbwd_code already encoded
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
    )

    # Models
    models = {
        "Ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=RANDOM_STATE
        ),
    }

    results = {}
    best_model_name = None
    best_r2 = -np.inf
    best_pipeline = None

    print("\nTraining models...")
    for name, model in models.items():
        print(f"  {name}...")
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results[name] = {"r2": float(r2), "mae": float(mae), "rmse": float(rmse)}
        print(f"    R2={r2:.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipe

    print(f"\nBest model: {best_model_name} (R2={best_r2:.4f})")

    # Save comparison
    with open(COMPARISON_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved model comparison to {COMPARISON_PATH}")

    # Save best model
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved best model ({best_model_name}) to {MODEL_PATH}")

    # Print comparison table
    print("\n=== Model Comparison ===")
    print(f"{'Model':<20} {'R2':>8} {'MAE':>8} {'RMSE':>8}")
    print("-" * 47)
    for name, m in results.items():
        star = " *" if name == best_model_name else ""
        print(f"{name:<20} {m['r2']:>8.4f} {m['mae']:>8.4f} {m['rmse']:>8.4f}{star}")

if __name__ == "__main__":
    main()
