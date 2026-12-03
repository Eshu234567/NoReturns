"""
Phase 4, 5 & 6: EDA, Model Development (4 Classification Algorithms), Evaluation, and SHAP Explainable AI
- Chronological 70% Train / 15% Validation / 15% Test split
- Compares Logistic Regression, Decision Tree, Random Forest, and XGBoost
- Computes Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, Brier Score, Confusion Matrix
- Generates EDA plots, ROC/PR curves, and SHAP Summary, Bar, and Waterfall visualisations
- Saves trained models, preprocessing artifacts, and reference statistics for the interactive UI
"""
import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data_loader import generate_thelook_data
from src.preprocessing import preprocess_dataset
from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    engineer_features,
)
from src.customer_segmentation import run_customer_segmentation
from src.database import init_and_populate_database

# Dark theme styling matching the presentation aesthetic
plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "font.size": 10,
})


def generate_eda_plots(df: pd.DataFrame, plots_dir: str = "static/plots") -> dict:
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Target Return Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["returned"].value_counts().sort_index()
    bars = ax.bar(["Not Returned (0)", "Returned (1)"], counts.values, color=["#238636", "#f85149"], width=0.55)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 80, f"{height:,} ({height/len(df):.1%})",
                ha="center", va="bottom", color="#e6edf3", fontweight="bold")
    ax.set_title("Binary Target Distribution: Returned vs Not Returned", pad=12, fontweight="bold")
    ax.set_ylabel("Number of Purchased Items")
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_return_distribution.png"), dpi=150)
    plt.close()

    # 2. Category-wise Return Rate
    cat_stats = (
        df.groupby("category")
        .agg(return_rate=("returned", "mean"), count=("returned", "count"))
        .sort_values("return_rate", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(cat_stats)))
    ax.barh(cat_stats.index, cat_stats["return_rate"] * 100, color=colors)
    for i, v in enumerate(cat_stats["return_rate"] * 100):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", color="#e6edf3", fontsize=9)
    ax.set_title("Return Percentage by Product Category", pad=12, fontweight="bold")
    ax.set_xlabel("Return Rate (%)")
    ax.set_xlim(0, max(cat_stats["return_rate"] * 100) * 1.15)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_category_returns.png"), dpi=150)
    plt.close()

    # 3. Correlation Heatmap of Key Numerical Features
    corr_cols = [
        "returned", "historical_return_rate", "previous_returns", "previous_purchases",
        "category_return_rate", "brand_return_rate", "sale_price", "retail_price",
        "num_of_item", "age", "customer_tenure"
    ]
    corr_matrix = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Matrix", pad=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_correlation_heatmap.png"), dpi=150)
    plt.close()

    # 4. Price Distribution by Return Outcome
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.kdeplot(data=df[df["returned"] == 0], x="sale_price", fill=True, label="Not Returned (0)", color="#238636", alpha=0.35, ax=ax)
    sns.kdeplot(data=df[df["returned"] == 1], x="sale_price", fill=True, label="Returned (1)", color="#f85149", alpha=0.35, ax=ax)
    ax.set_title("Sale Price Distribution by Return Outcome", pad=12, fontweight="bold")
    ax.set_xlabel("Sale Price ($ USD)")
    ax.set_ylabel("Density")
    ax.legend(facecolor="#161b22", edgecolor="#30363d")
    ax.grid( linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_price_distribution.png"), dpi=150)
    plt.close()

    # Summary statistics for UI
    brand_stats = (
        df.groupby("brand")
        .agg(return_rate=("returned", "mean"), count=("returned", "count"), avg_price=("sale_price", "mean"))
        .reset_index()
        .sort_values("return_rate", ascending=False)
        .to_dict(orient="records")
    )
    traffic_stats = (
        df.groupby("traffic_source")
        .agg(return_rate=("returned", "mean"), count=("returned", "count"))
        .reset_index()
        .sort_values("return_rate", ascending=False)
        .to_dict(orient="records")
    )
    monthly_stats = (
        df.assign(year_month=df["purchase_date"].dt.to_period("M").astype(str))
        .groupby("year_month")
        .agg(return_rate=("returned", "mean"), total_items=("returned", "count"), returns=("returned", "sum"))
        .reset_index()
        .tail(15)
        .to_dict(orient="records")
    )

    return {
        "total_items": int(len(df)),
        "total_orders": int(df["order_id"].nunique()),
        "total_customers": int(df["user_id"].nunique()),
        "overall_return_rate": float(df["returned"].mean()),
        "avg_sale_price": float(df["sale_price"].mean()),
        "category_stats": cat_stats.reset_index().to_dict(orient="records"),
        "brand_stats": brand_stats,
        "traffic_stats": traffic_stats,
        "monthly_stats": monthly_stats,
    }


def train_and_evaluate(df: pd.DataFrame, models_dir: str = "models", plots_dir: str = "static/plots"):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # Phase 5.2: Chronological Train (70%) / Validation (15%) / Test (15%) Split
    df = df.sort_values(["purchase_date", "order_id", "item_id"]).reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["returned"].values
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["returned"].values
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["returned"].values

    # Preprocessing pipeline: StandardScaler for numerical, OneHotEncoder for categorical
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    # Clean human-readable feature names after transformation
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = NUMERICAL_FEATURES + cat_feature_names

    X_train_proc_df = pd.DataFrame(X_train_proc, columns=all_feature_names)
    X_val_proc_df = pd.DataFrame(X_val_proc, columns=all_feature_names)
    X_test_proc_df = pd.DataFrame(X_test_proc, columns=all_feature_names)

    # Calculate positive class weight for XGBoost
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = round(neg_count / max(pos_count, 1), 3)

    # Phase 5.1: Compare 4 Classification Algorithms
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=7,
            min_samples_leaf=25,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    evaluation_results = {}
    roc_curves = {}
    pr_curves = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_proc_df, y_train)
        trained_models[name] = model

        y_prob = model.predict_proba(X_test_proc_df)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        brier = brier_score_loss(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)

        roc_curves[name] = (fpr, tpr, roc_auc)
        pr_curves[name] = (rec_curve, prec_curve, pr_auc)

        evaluation_results[name] = {
            "model_name": name,
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4),
            "pr_auc": round(float(pr_auc), 4),
            "brier_score": round(float(brier), 4),
            "confusion_matrix": cm,
        }

        # Save each individual model
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(models_dir, f"{safe_name}_model.pkl"))

    # Select best model by ROC-AUC (or XGBoost / Random Forest)
    best_model_name = max(evaluation_results.values(), key=lambda x: x["roc_auc"])["model_name"]
    # Also ensure primary SHAP tree model is XGBoost (or Random Forest if higher)
    shap_model_name = "XGBoost" if evaluation_results["XGBoost"]["roc_auc"] >= evaluation_results["Random Forest"]["roc_auc"] - 0.01 else "Random Forest"
    best_model = trained_models[shap_model_name]

    joblib.dump(best_model, os.path.join(models_dir, "return_model.pkl"))
    joblib.dump(preprocessor, os.path.join(models_dir, "preprocessing_pipeline.pkl"))

    # Plot ROC & Precision-Recall Comparison Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    palette = {
        "Logistic Regression": "#58a6ff",
        "Decision Tree": "#d29922",
        "Random Forest": "#3fb950",
        "XGBoost": "#f78166",
    }
    for name, (fpr, tpr, auc_val) in roc_curves.items():
        ax1.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=palette[name], linewidth=2)
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#8b949e", label="Random Baseline")
    ax1.set_title("ROC Curve Comparison (Test Set)", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", facecolor="#161b22", edgecolor="#30363d")
    ax1.grid(linestyle="--", alpha=0.4)

    for name, (rec_c, prec_c, pr_val) in pr_curves.items():
        ax2.plot(rec_c, prec_c, label=f"{name} (PR-AUC = {pr_val:.3f})", color=palette[name], linewidth=2)
    ax2.set_title("Precision-Recall Curve Comparison (Test Set)", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="upper right", facecolor="#161b22", edgecolor="#30363d")
    ax2.grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "model_roc_pr_curves.png"), dpi=150)
    plt.close()

    # Plot Confusion Matrices for all 4 models
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, res) in zip(axes.flat, evaluation_results.items()):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred: Keep (0)", "Pred: Return (1)"],
            yticklabels=["Actual: Keep (0)", "Actual: Return (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{name}\nROC-AUC: {res['roc_auc']:.3f} | F1: {res['f1_score']:.3f}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "model_confusion_matrices.png"), dpi=150)
    plt.close()

    # =========================================================================
    # Phase 6: Explainable AI using SHAP (TreeExplainer)
    # =========================================================================
    explainer = shap.TreeExplainer(best_model)
    # Use a representative sample of the chronological test set for global SHAP plots
    sample_size = min(400, len(X_test_proc_df))
    X_shap_sample = X_test_proc_df.iloc[:sample_size].copy()
    shap_explanation = explainer(X_shap_sample)

    # 1. SHAP Summary Beeswarm Plot
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_explanation, X_shap_sample, max_display=14, show=False)
    plt.title(f"SHAP Summary Plot — Feature Impact & Direction ({shap_model_name})", pad=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "shap_summary_beeswarm.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 2. SHAP Global Bar Plot
    plt.figure(figsize=(9, 6))
    shap.plots.bar(shap_explanation, max_display=14, show=False)
    plt.title(f"SHAP Global Feature Importance — Mean |SHAP Value| ({shap_model_name})", pad=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "shap_global_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 3. SHAP Waterfall Plot for a High-Risk Test Transaction
    test_probs = best_model.predict_proba(X_shap_sample)[:, 1]
    high_risk_idx = int(np.argmax(test_probs))
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_explanation[high_risk_idx], max_display=12, show=False)
    plt.title(f"SHAP Waterfall Explanation — High-Risk Order Item (Predicted Risk: {test_probs[high_risk_idx]:.1%})",
              pad=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "shap_waterfall_sample.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Compute global mean absolute SHAP importance table
    vals = shap_explanation.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    mean_abs_shap = np.abs(vals).mean(axis=0)
    shap_ranking = (
        pd.DataFrame({"feature": all_feature_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .head(20)
        .to_dict(orient="records")
    )

    # Save reference lookups for the UI interactive predictor (category/brand historical rates & costs)
    cat_lookup = (
        df.groupby("category")
        .agg(
            category_return_rate=("returned", "mean"),
            department=("department", lambda s: s.mode().iloc[0]),
            typical_price=("retail_price", "median"),
            typical_cost_ratio=("cost", lambda s: 0.48),
        )
        .to_dict(orient="index")
    )
    brand_lookup = (
        df.groupby("brand")
        .agg(brand_return_rate=("returned", "mean"))
        .to_dict(orient="index")
    )

    # Sample high-risk and low-risk test records for one-click preset inspection in UI
    test_records_with_preds = test_df.iloc[:sample_size].copy()
    test_records_with_preds["predicted_prob"] = test_probs
    top_high_risk = (
        test_records_with_preds.sort_values("predicted_prob", ascending=False)
        .head(15)
        .assign(
            purchase_date=lambda d: d["purchase_date"].astype(str),
            account_created_at=lambda d: d["account_created_at"].astype(str),
        )
        .to_dict(orient="records")
    )

    metadata = {
        "split_info": {
            "total_rows": n,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "train_date_range": [str(train_df["purchase_date"].min().date()), str(train_df["purchase_date"].max().date())],
            "val_date_range": [str(val_df["purchase_date"].min().date()), str(val_df["purchase_date"].max().date())],
            "test_date_range": [str(test_df["purchase_date"].min().date()), str(test_df["purchase_date"].max().date())],
        },
        "best_model_name": best_model_name,
        "primary_shap_model": shap_model_name,
        "models": evaluation_results,
        "shap_global_ranking": shap_ranking,
        "feature_names_out": all_feature_names,
        "category_lookup": cat_lookup,
        "brand_lookup": brand_lookup,
        "countries": sorted(df["country"].unique().tolist()),
        "traffic_sources": sorted(df["traffic_source"].unique().tolist()),
        "sample_high_risk_transactions": top_high_risk,
    }

    return metadata


def run_full_pipeline():
    print("--- Phase 1: Data Acquisition (TheLook eCommerce Schema) ---")
    raw_df = generate_thelook_data()
    print(f"Extracted {len(raw_df):,} raw order items.")

    print("--- Phase 2: Data Preprocessing & Leakage Prevention ---")
    clean_df = preprocess_dataset()
    print(f"Filtered to {len(clean_df):,} mature transactions (Complete & Returned).")

    print("--- Phase 3: Chronological Feature Engineering ---")
    fe_df = engineer_features()
    print(f"Engineered {len(FEATURE_COLUMNS)} pre-purchase features.")

    print("--- Phase 4: Exploratory Data Analysis ---")
    eda_summary = generate_eda_plots(fe_df)

    print("--- Phase 5 & 6: Model Training, Evaluation & SHAP Explainability ---")
    model_metadata = train_and_evaluate(fe_df)
    model_metadata["eda_summary"] = eda_summary

    print("--- Phase 7: Customer Behavioural Segmentation (K-Means) ---")
    segmentation_metadata = run_customer_segmentation()
    model_metadata["segmentation"] = segmentation_metadata

    print("--- Section 5 & Phase 8: Relational Database & Power BI Export ---")
    db_counts = init_and_populate_database(model_metadata=model_metadata)
    model_metadata["database_counts"] = db_counts

    with open("models/metrics_and_metadata.json", "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)

    print("\nPipeline complete! Model comparison on Chronological Test Set:")
    for m_name, m_metrics in model_metadata["models"].items():
        print(
            f"  {m_name:20s} | ROC-AUC: {m_metrics['roc_auc']:.4f} | PR-AUC: {m_metrics['pr_auc']:.4f} "
            f"| F1: {m_metrics['f1_score']:.4f} | Acc: {m_metrics['accuracy']:.4f}"
        )
    print(f"\nCustomer Segmentation (k=4, Silhouette={segmentation_metadata['silhouette_score_k4']:.4f}):")
    for s in segmentation_metadata["segments"]:
        print(f"  Segment {s['segment_id']} ({s['segment_name']:38s}): {s['customer_count']:3d} customers | Return Rate: {s['avg_return_rate']:.1%}")
    print(f"\nRelational Database Populated (data/noreturns.db): {db_counts}")


if __name__ == "__main__":
    run_full_pipeline()
