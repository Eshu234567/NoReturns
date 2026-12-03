"""
Phase 2: Data Preprocessing
Filters mature transactions (Complete and Returned; excludes Cancelled, Processing, Shipped),
removes PII / non-predictive columns, handles missing values, and enforces leakage-free cleanup.
"""
import os
import pandas as pd


def preprocess_dataset(raw_csv_path: str = "data/raw/thelook_consolidated_raw.csv",
                       out_path: str = "data/processed/cleaned_transactions.csv") -> pd.DataFrame:
    df = pd.read_csv(raw_csv_path)

    # 1. Filter to mature outcomes only (Section 2.1: Include Complete & Returned; Exclude Cancelled, Processing, Shipped)
    mature_statuses = ["Complete", "Returned"]
    df = df[df["item_status"].isin(mature_statuses)].copy()

    # 2. Construct binary target before dropping returned_at
    df["returned"] = df["returned_at"].notna().astype(int)

    # 3. Parse dates
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    df["account_created_at"] = pd.to_datetime(df["account_created_at"])

    # 4. Remove unnecessary / PII / data-leakage columns (Section 2 & Phase 2 Step 1)
    drop_cols = ["first_name", "last_name", "email", "sku", "returned_at", "item_status", "order_status"]
    existing_drop = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=existing_drop)

    # 5. Handle missing values (Phase 2 Step 2)
    num_cols = ["sale_price", "retail_price", "cost", "age", "num_of_item"]
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    cat_cols = ["category", "department", "brand", "gender", "country", "traffic_source"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Sort chronologically for time-based feature engineering and splitting
    df = df.sort_values(["purchase_date", "order_id", "item_id"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    cleaned = preprocess_dataset()
    print(f"Cleaned mature transactions: {len(cleaned)} rows. Return distribution:\n{cleaned['returned'].value_counts(normalize=True)}")
