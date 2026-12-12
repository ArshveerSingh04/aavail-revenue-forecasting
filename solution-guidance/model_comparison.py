
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from cslib import fetch_ts, engineer_features


TRAIN_DATA_DIR = "../cs-train"
PRODUCTION_DATA_DIR = "../cs-production"
MODEL_PATH = "models/sl-all-0_1.joblib"
OUTPUT_DIR = "analysis_results"


def calculate_metrics(actual, predicted, model_name):
    return {
        "model": model_name,
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
        "R2": r2_score(actual, predicted)
    }


def run_comparison():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading training and production data...")

    train_data = fetch_ts(TRAIN_DATA_DIR)
    production_data = fetch_ts(PRODUCTION_DATA_DIR)

    X_train, y_train, _ = engineer_features(train_data["all"])
    X_prod, y_prod, dates = engineer_features(production_data["all"])

    # 1. Random Forest
    random_forest = joblib.load(MODEL_PATH)
    rf_predictions = random_forest.predict(X_prod)

    # 2. Linear Regression
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    linear_predictions = linear_model.predict(X_prod)

    # 3. Historical 7-day average baseline
    baseline_predictions = X_prod["previous_7"].to_numpy() * (30 / 7)

    # Compare all models on the same production samples
    results = pd.DataFrame([
        calculate_metrics(y_prod, rf_predictions, "Random Forest"),
        calculate_metrics(y_prod, linear_predictions, "Linear Regression"),
        calculate_metrics(y_prod, baseline_predictions, "7-Day Average Baseline")
    ])

    print("\n--- MODEL COMPARISON ---")
    print(results.to_string(index=False))

    results.to_csv(
        os.path.join(OUTPUT_DIR, "model_comparison.csv"),
        index=False
    )

    # Save predictions for reproducibility
    predictions = pd.DataFrame({
        "date": dates,
        "actual_revenue": y_prod,
        "random_forest": rf_predictions,
        "linear_regression": linear_predictions,
        "baseline": baseline_predictions
    })

    predictions.to_csv(
        os.path.join(OUTPUT_DIR, "model_comparison_predictions.csv"),
        index=False
    )

    # Visual comparison of model errors
    plt.figure(figsize=(10, 6))
    plt.bar(results["model"], results["RMSE"])
    plt.title("Model Comparison - RMSE on Production Data")
    plt.xlabel("Model")
    plt.ylabel("RMSE (Lower is Better)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "model_comparison_rmse.png")
    )
    plt.close()

    # Actual vs predicted revenue for all models
    plt.figure(figsize=(14, 6))
    plt.plot(dates, y_prod, label="Actual Revenue")
    plt.plot(dates, rf_predictions, label="Random Forest")
    plt.plot(dates, linear_predictions, label="Linear Regression")
    plt.plot(dates, baseline_predictions, label="7-Day Average Baseline")
    plt.title("Actual vs Predicted Revenue - Model Comparison")
    plt.xlabel("Date")
    plt.ylabel("30-Day Revenue")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "model_comparison_predictions.png")
    )
    plt.close()

    print("\nComparison completed successfully.")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    run_comparison()
