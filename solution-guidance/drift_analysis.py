
import os
import numpy as np
import pandas as pd

from cslib import fetch_ts, engineer_features

TRAIN_DATA_DIR = "../cs-train"
PRODUCTION_DATA_DIR = "../cs-production"
OUTPUT_DIR = "analysis_results"



def calculate_psi(expected, actual, bins=10):
    """Calculate PSI using training quantiles and include all values."""

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return np.nan

    # Create bins from training data, with infinite outer boundaries.
    quantiles = np.percentile(
        expected, np.linspace(0, 100, bins + 1)
    )

    internal_edges = np.unique(quantiles[1:-1])
    breakpoints = np.concatenate((
        [-np.inf],
        internal_edges,
        [np.inf]
    ))

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    epsilon = 0.0001
    expected_pct = np.maximum(expected_pct, epsilon)
    actual_pct = np.maximum(actual_pct, epsilon)

    return float(np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    ))




def run_drift_analysis():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading training data...")
    train_data = fetch_ts(TRAIN_DATA_DIR, clean=False)

    print("Loading production data...")
    production_data = fetch_ts(PRODUCTION_DATA_DIR, clean=False)

    train_features, _, _ = engineer_features(train_data["all"])
    production_features, _, _ = engineer_features(production_data["all"])

    results = []

    for column in train_features.columns:
        train_values = train_features[column].dropna().values
        production_values = production_features[column].dropna().values

        if len(train_values) == 0 or len(production_values) == 0:
            continue

        if np.std(production_values) == 0:
            psi = np.nan
            status = "Check: zero production variance"
        else:
            psi = calculate_psi(train_values, production_values)

            if psi < 0.10:
                status = "No significant drift"
            elif psi < 0.25:
                status = "Moderate drift"
            else:
                status = "Significant drift"

        results.append({
            "feature": column,
            "training_mean": np.mean(train_values),
            "production_mean": np.mean(production_values),
            "training_std": np.std(train_values),
            "production_std": np.std(production_values),
            "psi": psi,
            "drift_status": status
        })

    results_df = pd.DataFrame(results)

    output_path = os.path.join(OUTPUT_DIR, "drift_report.csv")
    results_df.to_csv(output_path, index=False)

    print("\n--- DATA DRIFT REPORT ---")
    print(results_df.to_string(index=False))
    print(f"\nDrift report saved to: {output_path}")

if __name__ == "__main__":
    run_drift_analysis()
