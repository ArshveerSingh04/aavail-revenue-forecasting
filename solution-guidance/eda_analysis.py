
import os
import matplotlib.pyplot as plt
import pandas as pd

from cslib import fetch_data, convert_to_ts

DATA_DIR = "../cs-train"
OUTPUT_DIR = "analysis_results"


def run_eda():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading original training data...")
    df = fetch_data(DATA_DIR)

    # Basic dataset overview
    print("\n--- DATASET OVERVIEW ---")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Countries: {df['country'].nunique()}")
    print(f"Date range: {df['invoice_date'].min()} to {df['invoice_date'].max()}")
    print("\nMissing values:")
    print(df.isnull().sum())

    # 1. Revenue over time
    daily = convert_to_ts(df)

    plt.figure(figsize=(12, 5))
    plt.plot(pd.to_datetime(daily["date"]), daily["revenue"])
    plt.title("Daily Revenue Over Time")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_daily_revenue.png"))
    plt.close()

    # 2. Revenue by country
    country_revenue = (
        df.groupby("country")["price"]
        .sum()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(12, 6))
    country_revenue.plot(kind="bar")
    plt.title("Total Revenue by Country")
    plt.xlabel("Country")
    plt.ylabel("Total Revenue")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_country_revenue.png"))
    plt.close()

    # 3. Distribution of transaction prices
    plt.figure(figsize=(10, 5))
    df["price"].clip(
        upper=df["price"].quantile(0.99)
    ).hist(bins=50)
    plt.title("Transaction Price Distribution (99th Percentile Capped)")
    plt.xlabel("Transaction Price")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_price_distribution.png"))
    plt.close()

    # 4. Daily views and purchases
    plt.figure(figsize=(12, 5))
    plt.plot(pd.to_datetime(daily["date"]), daily["total_views"],
             label="Views")
    plt.plot(pd.to_datetime(daily["date"]), daily["purchases"],
             label="Purchases")
    plt.title("Daily Views and Purchases Over Time")
    plt.xlabel("Date")
    plt.ylabel("Count")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_views_purchases.png"))
    plt.close()

    # Save descriptive statistics
    df.describe(include="all").to_csv(
        os.path.join(OUTPUT_DIR, "eda_descriptive_statistics.csv")
    )

    print("\nEDA completed successfully.")
    print(f"Visualizations and statistics saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_eda()

