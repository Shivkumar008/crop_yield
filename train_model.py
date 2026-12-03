import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "data/crop_yield.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

CATEGORICAL_FEATURES = ["Crop", "Season", "State"]
NUMERIC_FEATURES = ["Crop_Year", "Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]
TARGET = "Yield"


def load_and_clean_data(path):
    df = pd.read_csv(path)
    # Strip trailing spaces from string columns (common in Indian agri datasets)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()

    # Drop rows with missing target or invalid area/yield
    df = df.dropna(subset=[TARGET])
    df = df[(df["Area"] > 0) & (df[TARGET] >= 0)]

    # Drop Production to prevent data leakage (Yield = Production / Area)
    if "Production" in df.columns:
        df = df.drop(columns=["Production"])

    return df


def build_preprocessor():
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, random_state=42),
    }


def evaluate(y_true, y_pred):
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    df = load_and_clean_data(DATA_PATH)
    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}
    best_model_name = None
    best_r2 = -float("inf")
    best_pipeline = None

    print("Training 4 models on real Indian crop yield data...")
    for name, regressor in get_models().items():
        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", regressor),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = evaluate(y_test, preds)
        results[name] = metrics
        print(f"  {name:20s} | MAE: {metrics['MAE']:8.4f} | RMSE: {metrics['RMSE']:8.4f} | R2: {metrics['R2']:.4f}")

        if metrics["R2"] > best_r2:
            best_r2 = metrics["R2"]
            best_model_name = name
            best_pipeline = pipe

    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "crop_yield_model.pkl"))
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump({"best_model": best_model_name, "results": results}, f, indent=2)

    print(f"\nSaved best model ({best_model_name}) to {MODELS_DIR}/crop_yield_model.pkl")


if __name__ == "__main__":
    main()