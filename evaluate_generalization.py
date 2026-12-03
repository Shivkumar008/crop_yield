import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline

from train_model import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    evaluate,
    get_models,
    load_and_clean_data,
)


def run_random_split(df):
    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scores = {}
    for name, reg in get_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", reg)])
        pipe.fit(X_train, y_train)
        scores[name] = evaluate(y_test, pipe.predict(X_test))
    return scores


def run_temporal_split(df, split_year=2015):
    train_df = df[df["Crop_Year"] <= split_year]
    test_df = df[df["Crop_Year"] > split_year]

    X_train, y_train = train_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES], train_df[TARGET]
    X_test, y_test = test_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES], test_df[TARGET]

    scores = {}
    for name, reg in get_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", reg)])
        pipe.fit(X_train, y_train)
        scores[name] = evaluate(y_test, pipe.predict(X_test))
    return scores


def run_spatial_split(df, n_splits=5):
    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET]
    groups = df["State"]
    gkf = GroupKFold(n_splits=n_splits)

    scores = {}
    for name, reg in get_models().items():
        fold_maes, fold_rmses, fold_r2s = [], [], []
        for train_idx, test_idx in gkf.split(X, y, groups):
            pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", reg)])
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            m = evaluate(y.iloc[test_idx], pipe.predict(X.iloc[test_idx]))
            fold_maes.append(m["MAE"])
            fold_rmses.append(m["RMSE"])
            fold_r2s.append(m["R2"])

        scores[name] = {
            "MAE": round(float(np.mean(fold_maes)), 4),
            "RMSE": round(float(np.mean(fold_rmses)), 4),
            "R2": round(float(np.mean(fold_r2s)), 4),
        }
    return scores


def plot_generalization(all_results):
    models = list(all_results["Random Split"].keys())
    splits = ["Random Split", "Unseen Years (>2015)", "Unseen States (Spatial)"]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, split in enumerate(splits):
        r2_vals = [max(all_results[split][m]["R2"], -0.5) for m in models]
        ax.bar(x + i * width, r2_vals, width, label=split)

    ax.set_ylabel("R² Score (Higher is Better)")
    ax.set_title("Model Generalization: Random vs. Unseen Years vs. Unseen States")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "generalization_comparison.png"), dpi=150)
    plt.close()


def main():
    df = load_and_clean_data(DATA_PATH)
    print(f"Loaded {len(df)} cleaned records across {df['State'].nunique()} states and years {df['Crop_Year'].min()}-{df['Crop_Year'].max()}.\n")

    all_results = {
        "Random Split": run_random_split(df),
        "Unseen Years (>2015)": run_temporal_split(df, split_year=2015),
        "Unseen States (Spatial)": run_spatial_split(df, n_splits=5),
    }

    for split_name, models_dict in all_results.items():
        print(f"=== {split_name} ===")
        for m_name, metrics in models_dict.items():
            print(f"  {m_name:20s} | MAE: {metrics['MAE']:8.4f} | RMSE: {metrics['RMSE']:8.4f} | R2: {metrics['R2']:.4f}")
        print()

    with open(os.path.join(MODELS_DIR, "generalization_metrics.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    plot_generalization(all_results)
    print(f"Saved results to {MODELS_DIR}/generalization_metrics.json and {MODELS_DIR}/generalization_comparison.png")


if __name__ == "__main__":
    main()