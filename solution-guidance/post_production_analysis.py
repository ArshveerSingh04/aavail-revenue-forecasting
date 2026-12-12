
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from cslib import fetch_ts, engineer_features


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_PATH = os.path.join("models", "sl-all-0_1.joblib")
PRODUCTION_DATA_DIR = os.path.join("..", "cs-production")
OUTPUT_DIR = "analysis_results"


# --------------------------------------------------
# Main analysis
# --------------------------------------------------

def run_analysis():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\nPOST-PRODUCTION ANALYSIS")
    print("-" * 45)

    # Load production dataset
    production_data = fetch_ts(PRODUCTION_DATA_DIR)

    if "all" not in production_data:
        raise ValueError("Aggregate production dataset not found.")

    X, y, dates = engineer_features(production_data["all"])

    if len(y) == 0:
        raise ValueError("No production evaluation samples available.")

    # Load trained model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    # Generate predictions
    predictions = model.predict(X)

    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y, predictions))
    mae = mean_absolute_error(y, predictions)
    r2 = r2_score(y, predictions)

    errors = predictions - y
    bias = np.mean(errors)

    print("Evaluation samples:", len(y))
    print("RMSE:", round(rmse, 2))
    print("MAE:", round(mae, 2))
    print("R2:", round(r2, 4))
    print("Mean prediction bias:", round(bias, 2))
    print("Overpredictions:", int(np.sum(errors > 0)))
    print("Underpredictions:", int(np.sum(errors < 0)))

    # Create results dataframe
    results = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "actual_revenue": y,
        "predicted_revenue": predictions,
        "prediction_error": errors,
        "absolute_error": np.abs(errors)
    })

    # Save predictions
    csv_path = os.path.join(
        OUTPUT_DIR,
        "production_predictions.csv"
    )

    results.to_csv(csv_path, index=False)

    # Save evaluation metrics
    metrics = pd.DataFrame([{
        "samples": len(y),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mean_prediction_bias": bias,
        "overpredictions": int(np.sum(errors > 0)),
        "underpredictions": int(np.sum(errors < 0))
    }])

    metrics.to_csv(
        os.path.join(OUTPUT_DIR, "evaluation_metrics.csv"),
        index=False
    )

    # Plot actual vs predicted revenue
    plt.figure(figsize=(12, 6))
    plt.plot(results["date"], results["actual_revenue"],
             label="Actual Revenue")
    plt.plot(results["date"], results["predicted_revenue"],
             label="Predicted Revenue")
    plt.title("Actual vs Predicted Production Revenue")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "actual_vs_predicted.png")
    )
    plt.close()

    # Plot prediction errors
    plt.figure(figsize=(12, 6))
    plt.plot(results["date"], results["prediction_error"])
    plt.axhline(y=0, linestyle="--")
    plt.title("Production Prediction Errors")
    plt.xlabel("Date")
    plt.ylabel("Prediction Error")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "prediction_errors.png")
    )
    plt.close()

    print("\nAnalysis completed successfully.")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    run_analysis()
