"""
Phase 3: Feature Engineering
Constructs product, customer, purchase, and strictly chronological historical
behavioural features (preventing any future data leakage).
"""
import os
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "sale_price",
    "retail_price",
    "cost",
    "price_difference",
    "price_margin_ratio",
    "age",
    "num_of_item",
    "customer_tenure",
    "purchase_month",
    "purchase_day_of_week",
    "purchase_hour",
    "weekend_purchase",
    "previous_purchases",
    "previous_returns",
    "historical_return_rate",
    "average_purchase_price",
    "purchase_frequency",
    "category_return_rate",
    "brand_return_rate",
    "category",
    "department",
    "brand",
    "gender",
    "country",
    "traffic_source",
]

NUMERICAL_FEATURES = [
    "sale_price",
    "retail_price",
    "cost",
    "price_difference",
    "price_margin_ratio",
    "age",
    "num_of_item",
    "customer_tenure",
    "purchase_month",
    "purchase_day_of_week",
    "purchase_hour",
    "weekend_purchase",
    "previous_purchases",
    "previous_returns",
    "historical_return_rate",
    "average_purchase_price",
    "purchase_frequency",
    "category_return_rate",
    "brand_return_rate",
]

CATEGORICAL_FEATURES = [
    "category",
    "department",
    "brand",
    "gender",
    "country",
    "traffic_source",
]


def engineer_features(clean_csv_path: str = "data/processed/cleaned_transactions.csv",
                      out_path: str = "data/processed/feature_engineered.csv") -> pd.DataFrame:
    df = pd.read_csv(clean_csv_path)
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    df["account_created_at"] = pd.to_datetime(df["account_created_at"])

    # Ensure strict chronological ordering
    df = df.sort_values(["purchase_date", "order_id", "item_id"]).reset_index(drop=True)

    # 1. Temporal & Customer Tenure features
    df["customer_tenure"] = np.maximum((df["purchase_date"] - df["account_created_at"]).dt.days, 1)
    df["purchase_month"] = df["purchase_date"].dt.month
    df["purchase_day_of_week"] = df["purchase_date"].dt.dayofweek
    df["purchase_hour"] = df["purchase_date"].dt.hour
    df["weekend_purchase"] = (df["purchase_day_of_week"] >= 5).astype(int)

    # 2. Product price & discount features
    df["price_difference"] = (df["sale_price"] - df["retail_price"]).round(2)
    df["price_margin_ratio"] = ((df["sale_price"] - df["cost"]) / np.maximum(df["sale_price"], 0.01)).round(4)

    # 3. Strictly chronological customer historical features (before current order)
    # Using cumulative counts/sums shifted by 1 per user so current item outcome is never leaked
    user_grp = df.groupby("user_id", sort=False)

    df["previous_purchases"] = user_grp.cumcount()
    df["previous_returns"] = user_grp["returned"].cumsum() - df["returned"]

    # Historical return rate = previous_returns / previous_purchases (0.0 when no history exists, per Phase 2 Step 2)
    df["historical_return_rate"] = np.where(
        df["previous_purchases"] > 0,
        df["previous_returns"] / df["previous_purchases"],
        0.0,
    ).round(4)

    prev_spend = user_grp["sale_price"].cumsum() - df["sale_price"]
    df["average_purchase_price"] = np.where(
        df["previous_purchases"] > 0,
        prev_spend / df["previous_purchases"],
        df["sale_price"],
    ).round(2)

    df["purchase_frequency"] = (df["previous_purchases"] / np.maximum(df["customer_tenure"] / 30.0, 0.5)).round(4)

    # 4. Chronological Category & Brand return rates (Bayesian smoothed expanding rate before current transaction)
    global_prior = 0.22
    smoothing_m = 15.0

    cat_grp = df.groupby("category", sort=False)
    cat_prev_count = cat_grp.cumcount()
    cat_prev_ret = cat_grp["returned"].cumsum() - df["returned"]
    df["category_return_rate"] = ((cat_prev_ret + smoothing_m * global_prior) / (cat_prev_count + smoothing_m)).round(4)

    brand_grp = df.groupby("brand", sort=False)
    brand_prev_count = brand_grp.cumcount()
    brand_prev_ret = brand_grp["returned"].cumsum() - df["returned"]
    df["brand_return_rate"] = ((brand_prev_ret + smoothing_m * global_prior) / (brand_prev_count + smoothing_m)).round(4)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    fe_df = engineer_features()
    print(f"Engineered {len(FEATURE_COLUMNS)} features across {len(fe_df)} transactions.")
