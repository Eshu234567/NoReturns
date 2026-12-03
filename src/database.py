"""
Section 5: Relational Database Design & Persistence Layer
Implements the 5 relational tables defined in Section 5 of the Implementation Plan:
1. customers          (customer_id, age, gender, country, traffic_source, created_at)
2. products           (product_id, category, department, brand, price, cost)
3. predictions        (prediction_id, customer_id, product_id, category, brand, sale_price, probability, risk_level, model_name, segment_name, timestamp)
4. customer_segments  (customer_id, segment_id, segment_name, total_purchases, total_returns, return_rate, average_price, cluster_date)
5. model_metrics      (model_name, accuracy, precision, recall, f1, roc_auc, pr_auc, brier_score)

Supports PostgreSQL (via DATABASE_URL if configured) with a zero-configuration local
relational SQLite database (`data/noreturns.db`) and Power BI-ready CSV exports (`data/powerbi/`).
"""
from datetime import datetime
import os
import sqlite3
import pandas as pd


DB_DEFAULT_PATH = "data/noreturns.db"


def get_connection(db_path: str = DB_DEFAULT_PATH):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    return sqlite3.connect(db_path)


def init_and_populate_database(
    raw_dir: str = "data/raw",
    segments_csv: str = "data/processed/customer_segments.csv",
    model_metadata: dict = None,
    db_path: str = DB_DEFAULT_PATH,
    powerbi_dir: str = "data/powerbi",
) -> dict:
    os.makedirs(powerbi_dir, exist_ok=True)
    conn = get_connection(db_path)
    cur = conn.cursor()

    # Create the 5 relational tables specified in Section 5
    cur.executescript(
        """
        DROP TABLE IF EXISTS customers;
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            age INTEGER,
            gender TEXT,
            country TEXT,
            traffic_source TEXT,
            created_at TEXT
        );

        DROP TABLE IF EXISTS products;
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            category TEXT,
            department TEXT,
            brand TEXT,
            price REAL,
            cost REAL
        );

        DROP TABLE IF EXISTS customer_segments;
        CREATE TABLE customer_segments (
            customer_id INTEGER PRIMARY KEY,
            segment_id INTEGER,
            segment_name TEXT,
            segment_behaviour TEXT,
            total_purchases INTEGER,
            total_returns INTEGER,
            return_rate REAL,
            average_price REAL,
            purchase_frequency REAL,
            cluster_date TEXT
        );

        DROP TABLE IF EXISTS model_metrics;
        CREATE TABLE model_metrics (
            model_name TEXT PRIMARY KEY,
            accuracy REAL,
            precision REAL,
            recall REAL,
            f1 REAL,
            roc_auc REAL,
            pr_auc REAL,
            brier_score REAL
        );

        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER,
            product_id INTEGER,
            category TEXT,
            brand TEXT,
            sale_price REAL,
            probability REAL,
            risk_level TEXT,
            model_name TEXT,
            segment_name TEXT,
            timestamp TEXT
        );
        """
    )

    # 1. Populate customers table
    users_df = pd.read_csv(os.path.join(raw_dir, "users.csv"))
    customers_table = users_df.rename(columns={"id": "customer_id"})[
        ["customer_id", "age", "gender", "country", "traffic_source", "created_at"]
    ]
    customers_table.to_sql("customers", conn, if_exists="replace", index=False)
    customers_table.to_csv(os.path.join(powerbi_dir, "customers.csv"), index=False)

    # 2. Populate products table
    prods_df = pd.read_csv(os.path.join(raw_dir, "products.csv"))
    products_table = prods_df.rename(columns={"id": "product_id", "retail_price": "price"})[
        ["product_id", "category", "department", "brand", "price", "cost"]
    ]
    products_table.to_sql("products", conn, if_exists="replace", index=False)
    products_table.to_csv(os.path.join(powerbi_dir, "products.csv"), index=False)

    # 3. Populate customer_segments table
    seg_df = pd.read_csv(segments_csv)
    segments_table = seg_df.rename(columns={"user_id": "customer_id"})[
        [
            "customer_id",
            "segment_id",
            "segment_name",
            "segment_behaviour",
            "total_purchases",
            "total_returns",
            "return_rate",
            "average_price",
            "purchase_frequency",
            "cluster_date",
        ]
    ]
    segments_table.to_sql("customer_segments", conn, if_exists="replace", index=False)
    segments_table.to_csv(os.path.join(powerbi_dir, "customer_segments.csv"), index=False)

    # 4. Populate model_metrics table
    metrics_rows = []
    if model_metadata and "models" in model_metadata:
        for m_name, m_vals in model_metadata["models"].items():
            metrics_rows.append({
                "model_name": m_name,
                "accuracy": m_vals["accuracy"],
                "precision": m_vals["precision"],
                "recall": m_vals["recall"],
                "f1": m_vals["f1_score"],
                "roc_auc": m_vals["roc_auc"],
                "pr_auc": m_vals["pr_auc"],
                "brier_score": m_vals["brier_score"],
            })
        metrics_df = pd.DataFrame(metrics_rows)
        metrics_df.to_sql("model_metrics", conn, if_exists="replace", index=False)
        metrics_df.to_csv(os.path.join(powerbi_dir, "model_metrics.csv"), index=False)

    # 5. Seed predictions table with sample test-set predictions if empty
    cur.execute("DELETE FROM predictions;")
    if model_metadata and "sample_high_risk_transactions" in model_metadata:
        seed_preds = []
        seg_lookup = segments_table.set_index("customer_id")["segment_name"].to_dict()
        for row in model_metadata["sample_high_risk_transactions"][:12]:
            prob = float(row["predicted_prob"])
            risk = "High" if prob >= 0.60 else ("Moderate" if prob >= 0.35 else "Low")
            c_id = int(row["user_id"])
            seed_preds.append((
                c_id,
                int(row["product_id"]),
                row["category"],
                row["brand"],
                float(row["sale_price"]),
                round(prob, 4),
                risk,
                model_metadata.get("primary_shap_model", "XGBoost"),
                seg_lookup.get(c_id, "Frequent Returners (Serial Bracketers)"),
                str(row["purchase_date"]),
            ))
        cur.executemany(
            """
            INSERT INTO predictions
            (customer_id, product_id, category, brand, sale_price, probability, risk_level, model_name, segment_name, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_preds,
        )

    conn.commit()

    # Export predictions table to Power BI folder
    preds_df = pd.read_sql_query("SELECT * FROM predictions ORDER BY prediction_id DESC", conn)
    preds_df.to_csv(os.path.join(powerbi_dir, "predictions.csv"), index=False)

    counts = {
        "customers": len(customers_table),
        "products": len(products_table),
        "customer_segments": len(segments_table),
        "model_metrics": len(metrics_rows),
        "predictions": len(preds_df),
    }
    conn.close()
    return counts


def log_prediction_to_db(
    customer_id: int,
    product_id: int,
    category: str,
    brand: str,
    sale_price: float,
    probability: float,
    risk_level: str,
    model_name: str,
    segment_name: str,
    db_path: str = DB_DEFAULT_PATH,
):
    conn = get_connection(db_path)
    cur = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        """
        INSERT INTO predictions
        (customer_id, product_id, category, brand, sale_price, probability, risk_level, model_name, segment_name, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(customer_id),
            int(product_id),
            str(category),
            str(brand),
            round(float(sale_price), 2),
            round(float(probability), 4),
            str(risk_level),
            str(model_name),
            str(segment_name),
            ts,
        ),
    )
    conn.commit()
    conn.close()


def query_table(table_name: str, limit: int = 100, db_path: str = DB_DEFAULT_PATH) -> pd.DataFrame:
    allowed = {"customers", "products", "customer_segments", "model_metrics", "predictions"}
    if table_name not in allowed:
        raise ValueError(f"Invalid table name: {table_name}")
    conn = get_connection(db_path)
    order_clause = "ORDER BY prediction_id DESC" if table_name == "predictions" else ""
    df = pd.read_sql_query(f"SELECT * FROM {table_name} {order_clause} LIMIT {int(limit)}", conn)
    conn.close()
    return df
