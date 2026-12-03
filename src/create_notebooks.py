"""
Helper script to generate the Phase 1 presentation Jupyter Notebooks
covering Data Acquisition, Preprocessing, Feature Engineering, EDA,
Classification Models, and SHAP Explainability.
"""
import json
import os


def make_notebook(cells, out_path):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)


def md_cell(source_lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source_lines]}


def code_cell(source_lines):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source_lines],
    }


def generate_all_notebooks():
    # 1. Data Acquisition & Preprocessing
    make_notebook(
        [
            md_cell([
                "# Phase 1 & 2: Data Acquisition & Preprocessing",
                "Extracts and cleans TheLook eCommerce transaction records (`users`, `orders`, `order_items`, `products`), filters mature outcomes (`Complete` and `Returned`), and strips leakage fields (`returned_at`, post-purchase statuses, and PII)."
            ]),
            code_cell([
                "import sys; sys.path.append('..')",
                "import pandas as pd",
                "from src.data_loader import generate_thelook_data",
                "from src.preprocessing import preprocess_dataset",
                "",
                "raw_df = generate_thelook_data(raw_dir='../data/raw')",
                "clean_df = preprocess_dataset('../data/raw/thelook_consolidated_raw.csv', '../data/processed/cleaned_transactions.csv')",
                "print('Mature transactions:', len(clean_df))",
                "clean_df.head()"
            ]),
        ],
        "notebooks/01_data_acquisition_and_preprocessing.ipynb",
    )

    # 2. Feature Engineering & EDA
    make_notebook(
        [
            md_cell([
                "# Phase 3 & 4: Chronological Feature Engineering & Exploratory Data Analysis",
                "Constructs strictly chronological historical customer return features (`previous_purchases`, `previous_returns`, `historical_return_rate`, `customer_tenure`, `category_return_rate`) with zero future data leakage."
            ]),
            code_cell([
                "import sys; sys.path.append('..')",
                "import pandas as pd",
                "from src.feature_engineering import engineer_features, FEATURE_COLUMNS",
                "",
                "fe_df = engineer_features('../data/processed/cleaned_transactions.csv', '../data/processed/feature_engineered.csv')",
                "print('Engineered features:', len(FEATURE_COLUMNS))",
                "fe_df[FEATURE_COLUMNS + ['returned']].head()"
            ]),
        ],
        "notebooks/02_feature_engineering_and_eda.ipynb",
    )

    # 3. Model Training, Evaluation & SHAP Explainability
    make_notebook(
        [
            md_cell([
                "# Phase 5 & 6: Classification Models & SHAP Explainable AI",
                "Compares **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** on a chronological 70/15/15 split and explains predictions using `shap.TreeExplainer`."
            ]),
            code_cell([
                "import sys; sys.path.append('..')",
                "import json",
                "import pandas as pd",
                "",
                "with open('../models/metrics_and_metadata.json') as f:",
                "    meta = json.load(f)",
                "pd.DataFrame(list(meta['models'].values())).drop(columns=['confusion_matrix'])"
            ]),
        ],
        "notebooks/03_models_and_shap_explainability.ipynb",
    )

    # 4. Customer Behavioural Segmentation & Relational Database
    make_notebook(
        [
            md_cell([
                "# Phase 7 & Section 5: K-Means Customer Behavioural Segmentation & Database Persistence",
                "Clusters customers into 4 behavioural segments using `StandardScaler` + `KMeans(n_clusters=4)` on historical customer aggregates (`total_purchases`, `total_returns`, `return_rate`, `average_price`, `purchase_frequency`, `num_categories_purchased`), evaluates Elbow Method & Silhouette Score, and populates the 5 relational database tables (`customers`, `products`, `customer_segments`, `model_metrics`, `predictions`)."
            ]),
            code_cell([
                "import sys; sys.path.append('..')",
                "import pandas as pd",
                "from src.customer_segmentation import run_customer_segmentation",
                "from src.database import query_table",
                "",
                "seg_results = run_customer_segmentation('../data/processed/feature_engineered.csv', '../data/processed/customer_segments.csv', '../models', '../static/plots')",
                "print('Silhouette Score (k=4):', seg_results['silhouette_score_k4'])",
                "pd.DataFrame(seg_results['segments'])"
            ]),
            code_cell([
                "# Inspect populated relational database tables",
                "query_table('customer_segments', limit=10, db_path='../data/noreturns.db')"
            ]),
        ],
        "notebooks/04_customer_segmentation_and_database.ipynb",
    )


if __name__ == "__main__":
    generate_all_notebooks()
    print("Generated presentation notebooks in notebooks/")
