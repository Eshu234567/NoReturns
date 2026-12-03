"""
NoReturns — Cross-Category E-Commerce Return Intelligence
Complete Interactive Streamlit Application (All 8 Phases: Data Pipeline, EDA,
4 Classification Algorithms, Real-Time SHAP Explainability, K-Means Customer
Behavioural Segmentation, Deep Analytics, & Relational Database Integration).
"""
import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.feature_engineering import FEATURE_COLUMNS
from src.customer_segmentation import predict_customer_segment
from src.database import log_prediction_to_db, query_table

st.set_page_config(
    page_title="NoReturns | E-Commerce Return Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark UI CSS matching the implementation blueprint
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .metric-label { color: #8b949e; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { color: #f0f6fc; font-size: 1.8rem; font-weight: 700; margin-top: 4px; }
    .metric-sub { color: #58a6ff; font-size: 0.82rem; margin-top: 4px; }
    .risk-badge-high {
        background: rgba(248, 81, 73, 0.18);
        color: #ff7b72;
        border: 1px solid rgba(248, 81, 73, 0.45);
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .risk-badge-med {
        background: rgba(210, 153, 34, 0.18);
        color: #e3b341;
        border: 1px solid rgba(210, 153, 34, 0.45);
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .risk-badge-low {
        background: rgba(35, 134, 54, 0.2);
        color: #56d364;
        border: 1px solid rgba(35, 134, 54, 0.5);
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .segment-pill {
        background: rgba(88, 166, 255, 0.15);
        color: #79c0ff;
        border: 1px solid rgba(88, 166, 255, 0.4);
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.84rem;
        display: inline-block;
    }
    .factor-row {
        display: flex;
        justify-content: space-between;
        padding: 8px 12px;
        border-bottom: 1px solid #21262d;
        font-size: 0.92rem;
    }
    .pos-impact { color: #ff7b72; font-weight: 600; }
    .neg-impact { color: #56d364; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    with open("models/metrics_and_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    preprocessor = joblib.load("models/preprocessing_pipeline.pkl")
    models = {
        "XGBoost": joblib.load("models/xgboost_model.pkl"),
        "Random Forest": joblib.load("models/random_forest_model.pkl"),
        "Decision Tree": joblib.load("models/decision_tree_model.pkl"),
        "Logistic Regression": joblib.load("models/logistic_regression_model.pkl"),
    }
    primary_model = joblib.load("models/return_model.pkl")
    explainer = shap.TreeExplainer(primary_model)
    clustering_model = joblib.load("models/clustering_model.pkl")
    clustering_scaler = joblib.load("models/clustering_scaler.pkl")
    return meta, preprocessor, models, primary_model, explainer, clustering_model, clustering_scaler


@st.cache_data
def load_datasets():
    fe_df = pd.read_csv("data/processed/feature_engineered.csv")
    seg_df = pd.read_csv("data/processed/customer_segments.csv")
    return fe_df, seg_df


meta, preprocessor, models, primary_model, explainer, clustering_model, clustering_scaler = load_artifacts()
eda = meta["eda_summary"]
seg_meta = meta["segmentation"]

# Sidebar Header & Navigation
with st.sidebar:
    st.markdown("## 📦 NoReturns")
    st.caption("**Predict. Explain. Segment.**  \nCross-Category E-Commerce Return Intelligence (Full End-to-End Build)")
    st.divider()
    page = st.radio(
        "Application Sections",
        [
            "1. Overview Dashboard",
            "2. Return Prediction & Live SHAP",
            "3. Explainability & Model Evaluation",
            "4. Customer Behavioural Segmentation",
            "5. Data Analytics & Database Explorer",
        ],
    )
    st.divider()
    st.markdown("##### System Architecture Status")
    st.success("All 8 Phases Active (Complete Project)")
    st.caption(
        f"**Dataset**: TheLook eCommerce ({eda['total_items']:,} items)  \n"
        f"**Classification**: 4 Models (Best AUC: {meta['models'][meta['best_model_name']]['roc_auc']:.3f})  \n"
        f"**Explainability**: SHAP TreeExplainer  \n"
        f"**Segmentation**: K-Means (4 Customer Clusters)  \n"
        f"**Database**: `data/noreturns.db` (5 Relational Tables)"
    )

# Top Banner
st.markdown("### NoReturns — Cross-Category E-Commerce Return Intelligence")
st.caption("An Explainable Framework for Pre-Purchase Return Prediction and Customer Behavioural Segmentation")

# ==============================================================================
# PAGE 1: OVERVIEW DASHBOARD (Phase 8 Page 1)
# ==============================================================================
if page == "1. Overview Dashboard":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Total Mature Purchases</div>
                <div class="metric-value">{eda['total_items']:,}</div>
                <div class="metric-sub">Across {eda['total_orders']:,} completed orders</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Overall Return Rate</div>
                <div class="metric-value">{eda['overall_return_rate']:.1%}</div>
                <div class="metric-sub">Leakage-free mature transactions</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        best_m = meta["models"][meta["best_model_name"]]
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Best Classifier ROC-AUC</div>
                <div class="metric-value">{best_m['roc_auc']:.3f}</div>
                <div class="metric-sub">{meta['best_model_name']} (Chronological Test)</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Customer Segments</div>
                <div class="metric-value">{seg_meta['n_clusters']}</div>
                <div class="metric-sub">{seg_meta['total_customers_clustered']:,} customers (Silhouette: {seg_meta['silhouette_score_k4']:.3f})</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("#### Exploratory Data Analysis & Return Distribution (Phase 4)")
    col_a, col_b = st.columns(2)
    with col_a:
        st.image("static/plots/eda_return_distribution.png", caption="Binary Target Distribution (Returned vs Not Returned)", width="stretch")
        st.image("static/plots/eda_price_distribution.png", caption="Sale Price Density by Return Outcome", width="stretch")
    with col_b:
        st.image("static/plots/eda_category_returns.png", caption="Category-Wise Return Rate (%)", width="stretch")
        st.image("static/plots/eda_correlation_heatmap.png", caption="Pre-Purchase Feature Correlation Matrix", width="stretch")

    st.markdown("#### High-Risk Transactions Detected in Chronological Test Set")
    high_risk_df = pd.DataFrame(meta["sample_high_risk_transactions"])[
        [
            "item_id", "user_id", "category", "brand", "sale_price",
            "previous_purchases", "historical_return_rate", "predicted_prob", "returned"
        ]
    ].copy()
    high_risk_df["predicted_prob"] = (high_risk_df["predicted_prob"] * 100).round(1).astype(str) + "%"
    high_risk_df["historical_return_rate"] = (high_risk_df["historical_return_rate"] * 100).round(1).astype(str) + "%"
    st.dataframe(high_risk_df, width="stretch", hide_index=True)

# ==============================================================================
# PAGE 2: RETURN PREDICTION & LIVE SHAP + CUSTOMER SEGMENTATION (Phase 8 Page 2)
# ==============================================================================
elif page == "2. Return Prediction & Live SHAP":
    st.markdown("#### Pre-Purchase Return Risk Predictor, Live SHAP & Customer Segment Assignment")
    st.write(
        "Given a customer and a product they intend to purchase, this module predicts: "
        "**(1) Whether the item is likely to be returned**, **(2) Exact return probability**, "
        "**(3) Which SHAP factors drive the prediction**, and **(4) Which behavioural segment the customer belongs to** — "
        "and logs every prediction to the relational database (`predictions` table)."
    )

    preset_col, model_col = st.columns([2, 1])
    with preset_col:
        preset = st.selectbox(
            "Quick Scenario Preset",
            [
                "Custom / Manual Input",
                "High-Risk Scenario: Serial returner buying expensive Dress in multi-item basket",
                "Moderate-Risk Scenario: Occasional shopper buying Men's Jeans",
                "Low-Risk Scenario: Loyal customer buying Socks & Hosiery",
            ],
        )
    with model_col:
        selected_model_name = st.selectbox(
            "Active Classification Model",
            ["XGBoost", "Random Forest", "Logistic Regression", "Decision Tree"],
            index=0,
        )

    if "High-Risk" in preset:
        def_cat, def_brand, def_price, def_retail = "Dresses", "Allegra K", 148.0, 155.0
        def_age, def_gender, def_country, def_traffic = 24, "F", "United States", "Display"
        def_prev_purch, def_prev_ret, def_basket, def_tenure, def_cats = 12, 6, 3, 180, 4
        def_weekend = True
    elif "Low-Risk" in preset:
        def_cat, def_brand, def_price, def_retail = "Socks & Hosiery", "Hanes", 16.0, 16.0
        def_age, def_gender, def_country, def_traffic = 44, "M", "United States", "Email"
        def_prev_purch, def_prev_ret, def_basket, def_tenure, def_cats = 14, 1, 1, 340, 5
        def_weekend = False
    else:
        def_cat, def_brand, def_price, def_retail = "Jeans", "Calvin Klein", 75.0, 82.0
        def_age, def_gender, def_country, def_traffic = 28, "F", "United States", "Search"
        def_prev_purch, def_prev_ret, def_basket, def_tenure, def_cats = 6, 2, 2, 150, 3
        def_weekend = False

    categories_list = sorted(list(meta["category_lookup"].keys()))
    brands_list = sorted(list(meta["brand_lookup"].keys()))

    with st.form("prediction_form"):
        f_col1, f_col2, f_col3 = st.columns(3)

        with f_col1:
            st.markdown("##### A. Product Features")
            category = st.selectbox("Product Category", categories_list, index=categories_list.index(def_cat))
            brand = st.selectbox("Product Brand", brands_list, index=brands_list.index(def_brand))
            sale_price = st.number_input("Sale Price ($ USD)", min_value=5.0, max_value=500.0, value=float(def_price), step=5.0)
            retail_price = st.number_input("Retail Price ($ USD)", min_value=5.0, max_value=500.0, value=float(def_retail), step=5.0)

        with f_col2:
            st.markdown("##### B. Customer & Order Context")
            age = st.slider("Customer Age", min_value=18, max_value=75, value=int(def_age))
            gender = st.selectbox("Gender", ["F", "M"], index=0 if def_gender == "F" else 1)
            country = st.selectbox("Country", meta["countries"], index=meta["countries"].index(def_country))
            traffic_source = st.selectbox("Traffic Source", meta["traffic_sources"], index=meta["traffic_sources"].index(def_traffic))
            num_of_item = st.slider("Items in Current Order Basket", min_value=1, max_value=8, value=int(def_basket))

        with f_col3:
            st.markdown("##### C. Historical Behaviour (Pre-Purchase)")
            previous_purchases = st.number_input("Previous Completed Purchases", min_value=0, max_value=100, value=int(def_prev_purch))
            previous_returns = st.number_input(
                "Previous Returned Items",
                min_value=0,
                max_value=int(max(previous_purchases, 50)),
                value=int(min(def_prev_ret, previous_purchases)),
            )
            customer_tenure = st.number_input("Customer Tenure (Days since signup)", min_value=1, max_value=1500, value=int(def_tenure))
            avg_purchase_price = st.number_input("Historical Avg Purchase Price ($)", min_value=5.0, max_value=500.0, value=float(def_price), step=5.0)
            num_cats_purchased = st.slider("Distinct Categories Purchased Historically", min_value=1, max_value=12, value=int(def_cats))
            weekend_purchase = st.checkbox("Weekend Purchase (Sat/Sun)", value=def_weekend)

        submitted = st.form_submit_button("Predict Return Risk, Explain with SHAP & Classify Customer Segment", width="stretch")

    # Compute engineered features for single instance
    cat_info = meta["category_lookup"][category]
    brand_info = meta["brand_lookup"][brand]
    department = cat_info["department"]
    cost = round(retail_price * cat_info["typical_cost_ratio"], 2)
    price_difference = round(sale_price - retail_price, 2)
    price_margin_ratio = round((sale_price - cost) / max(sale_price, 0.01), 4)
    safe_prev_ret = min(previous_returns, previous_purchases)
    historical_return_rate = round(safe_prev_ret / previous_purchases, 4) if previous_purchases > 0 else 0.0
    purchase_frequency = round(previous_purchases / max(customer_tenure / 30.0, 0.5), 4)

    input_row = pd.DataFrame([{
        "sale_price": sale_price,
        "retail_price": retail_price,
        "cost": cost,
        "price_difference": price_difference,
        "price_margin_ratio": price_margin_ratio,
        "age": age,
        "num_of_item": num_of_item,
        "customer_tenure": customer_tenure,
        "purchase_month": 11,
        "purchase_day_of_week": 6 if weekend_purchase else 2,
        "purchase_hour": 14,
        "weekend_purchase": 1 if weekend_purchase else 0,
        "previous_purchases": previous_purchases,
        "previous_returns": safe_prev_ret,
        "historical_return_rate": historical_return_rate,
        "average_purchase_price": avg_purchase_price,
        "purchase_frequency": purchase_frequency,
        "category_return_rate": round(cat_info["category_return_rate"], 4),
        "brand_return_rate": round(brand_info["brand_return_rate"], 4),
        "category": category,
        "department": department,
        "brand": brand,
        "gender": gender,
        "country": country,
        "traffic_source": traffic_source,
    }])[FEATURE_COLUMNS]

    X_single_proc = preprocessor.transform(input_row)
    X_single_proc_df = pd.DataFrame(X_single_proc, columns=meta["feature_names_out"])

    active_model = models[selected_model_name]
    prob = float(active_model.predict_proba(X_single_proc_df)[0, 1])

    if prob >= 0.60:
        risk_label = "High Predicted Risk"
        risk_short = "High"
        badge_class = "risk-badge-high"
    elif prob >= 0.35:
        risk_label = "Moderate Predicted Risk"
        risk_short = "Moderate"
        badge_class = "risk-badge-med"
    else:
        risk_label = "Low Predicted Risk"
        risk_short = "Low"
        badge_class = "risk-badge-low"

    # Predict Customer Behavioural Segment using K-Means (Phase 7)
    seg_pred = predict_customer_segment(
        total_purchases=previous_purchases,
        total_returns=safe_prev_ret,
        average_price=avg_purchase_price,
        customer_tenure_days=customer_tenure,
        num_categories=num_cats_purchased,
        scaler=clustering_scaler,
        kmeans_model=clustering_model,
        persona_map=seg_meta["persona_map"],
    )

    # Log to SQLite / PostgreSQL predictions table when user clicks submit
    if submitted:
        log_prediction_to_db(
            customer_id=9001,
            product_id=101,
            category=category,
            brand=brand,
            sale_price=sale_price,
            probability=prob,
            risk_level=risk_short,
            model_name=selected_model_name,
            segment_name=seg_pred["segment_name"],
        )
        st.toast(f"Logged prediction ({prob:.1%} risk, {seg_pred['segment_name']}) to database table `predictions`!", icon="✅")

    # Compute individual SHAP values using TreeExplainer
    single_shap = explainer(X_single_proc_df)
    shap_vals = single_shap.values[0]
    if shap_vals.ndim > 1:
        shap_vals = shap_vals[:, 1]

    contrib_df = pd.DataFrame({
        "feature": meta["feature_names_out"],
        "shap_value": shap_vals,
        "abs_shap": np.abs(shap_vals),
    }).sort_values("abs_shap", ascending=False)

    res_left, res_right = st.columns([1.08, 1.32])

    with res_left:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div class="metric-label">Predicted Return Probability ({selected_model_name})</div>
                        <div class="metric-value" style="font-size:2.35rem;">{prob:.1%}</div>
                    </div>
                    <span class="{badge_class}">{risk_label}</span>
                </div>
                <div style="margin-top:10px; padding-top:10px; border-top:1px solid #21262d;">
                    <span class="metric-label">Customer Behavioural Segment (K-Means):</span><br/>
                    <span class="segment-pill" style="margin-top:5px;">Segment {seg_pred['segment_id']}: {seg_pred['segment_name']}</span>
                    <div style="font-size:0.84rem; color:#8b949e; margin-top:6px;">
                        <b>Profile:</b> {seg_pred['behaviour']}<br/>
                        <b>Recommended Action:</b> {seg_pred['strategy']}
                    </div>
                </div>
                <hr style="border-color:#21262d; margin: 12px 0;">
                <div style="font-weight:600; margin-bottom:6px; color:#e6edf3;">Top Factors Contributing to Prediction (SHAP Log-Odds)</div>
            """,
            unsafe_allow_html=True,
        )

        top_8 = contrib_df.head(8)
        rows_html = ""
        for _, r in top_8.iterrows():
            val = r["shap_value"]
            sign = "+" if val >= 0 else ""
            cls = "pos-impact" if val >= 0 else "neg-impact"
            direction = "↑ increases risk" if val >= 0 else "↓ decreases risk"
            feat_clean = r["feature"].replace("_", " ").title()
            rows_html += (
                f'<div class="factor-row">'
                f'<span>{feat_clean}</span>'
                f'<span class="{cls}">{sign}{val:.3f} ({direction})</span>'
                f'</div>'
            )
        st.markdown(rows_html + "</div>", unsafe_allow_html=True)

        st.markdown("##### Cross-Model Probability Consensus")
        consensus_cols = st.columns(4)
        for idx, (m_name, m_obj) in enumerate(models.items()):
            p_val = float(m_obj.predict_proba(X_single_proc_df)[0, 1])
            consensus_cols[idx].metric(m_name, f"{p_val:.1%}")

    with res_right:
        st.markdown("##### Individual SHAP Waterfall Explanation")
        fig_wf = plt.figure(figsize=(8.5, 5.6))
        shap.plots.waterfall(single_shap[0], max_display=10, show=False)
        plt.title(f"Individual Prediction Explanation (Return Risk = {prob:.1%})", pad=12, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_wf, clear_figure=True)

# ==============================================================================
# PAGE 3: EXPLAINABILITY & MODEL EVALUATION (Phases 5 & 6)
# ==============================================================================
elif page == "3. Explainability & Model Evaluation":
    st.markdown("#### Phase 6: Global SHAP Explainable AI Analysis")
    st.write(
        "Global and local SHAP visualisations computed via `shap.TreeExplainer` explain which "
        "pre-purchase features influence predictions most overall, which increase return risk, and which decrease return risk."
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("##### 1. SHAP Summary Beeswarm Plot (Direction & Impact)")
        st.image("static/plots/shap_summary_beeswarm.png", width="stretch")
    with c_right:
        st.markdown("##### 2. SHAP Global Bar Plot (Mean |SHAP| Importance)")
        st.image("static/plots/shap_global_bar.png", width="stretch")

    w_left, w_right = st.columns([1.2, 1])
    with w_left:
        st.markdown("##### 3. Sample High-Risk Waterfall Explanation")
        st.image("static/plots/shap_waterfall_sample.png", width="stretch")
    with w_right:
        st.markdown("##### Top 15 Features Ranked by Mean |SHAP Value|")
        rank_df = pd.DataFrame(meta["shap_global_ranking"]).head(15)
        rank_df["mean_abs_shap"] = rank_df["mean_abs_shap"].round(4)
        st.dataframe(rank_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Phase 5: 4-Algorithm Classification Benchmark & Chronological Split")
    split = meta["split_info"]
    st.info(
        f"**Chronological Validation Strategy (Zero Data Leakage)**: "
        f"Train Set (70%: {split['train_rows']:,} items, {split['train_date_range'][0]} to {split['train_date_range'][1]}) → "
        f"Validation Set (15%: {split['val_rows']:,} items, {split['val_date_range'][0]} to {split['val_date_range'][1]}) → "
        f"Test Set (15%: {split['test_rows']:,} items, {split['test_date_range'][0]} to {split['test_date_range'][1]})."
    )

    metrics_table = pd.DataFrame(list(meta["models"].values())).drop(columns=["confusion_matrix"])
    metrics_table = metrics_table.rename(columns={
        "model_name": "Algorithm",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "brier_score": "Brier Score (Calibration)",
    }).sort_values("ROC-AUC", ascending=False)
    st.dataframe(metrics_table, width="stretch", hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.image("static/plots/model_roc_pr_curves.png", caption="ROC & Precision-Recall Curves (Test Set)", width="stretch")
    with col2:
        st.image("static/plots/model_confusion_matrices.png", caption="2x2 Confusion Matrices Across All 4 Classifiers", width="stretch")

# ==============================================================================
# PAGE 4: CUSTOMER BEHAVIOURAL SEGMENTATION (Phase 7 & Phase 8 Page 4)
# ==============================================================================
elif page == "4. Customer Behavioural Segmentation":
    st.markdown("#### Phase 7: Customer Behavioural Segmentation (Unsupervised K-Means Clustering)")
    st.write(
        "Groups all **850 customers** according to their historical shopping and return behaviour aggregates "
        "(`total_purchases`, `total_returns`, `return_rate`, `average_price`, `purchase_frequency`, `num_categories_purchased`) "
        "using `StandardScaler` and `KMeans(n_clusters=4)`."
    )

    # Top KPI cards for the 4 segments
    seg_cols = st.columns(4)
    for idx, seg in enumerate(seg_meta["segments"]):
        with seg_cols[idx]:
            st.markdown(
                f"""<div class="metric-card" style="border-top: 3px solid {seg['color']};">
                    <div class="metric-label">Segment {seg['segment_id']} ({seg['customer_share']:.1%} of base)</div>
                    <div style="font-size:1.05rem; font-weight:700; color:#f0f6fc; margin-top:4px;">{seg['segment_name']}</div>
                    <div class="metric-value" style="font-size:1.55rem; color:{seg['color']};">{seg['avg_return_rate']:.1%} Return Rate</div>
                    <div class="metric-sub">{seg['customer_count']} customers | Avg {seg['avg_purchases']:.1f} orders | ${seg['avg_purchase_price']:.0f} avg price</div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("##### Cluster Profiles & Actionable Business Recommendations (Section 7.3 & 9.4)")
    seg_table = pd.DataFrame(seg_meta["segments"])[
        [
            "segment_id", "segment_name", "behaviour", "customer_count",
            "avg_purchases", "avg_returns", "avg_return_rate", "avg_purchase_price",
            "avg_purchase_frequency", "avg_categories", "strategy"
        ]
    ].copy()
    seg_table["avg_return_rate"] = (seg_table["avg_return_rate"] * 100).round(1).astype(str) + "%"
    seg_table = seg_table.rename(columns={
        "segment_id": "Seg ID",
        "segment_name": "Persona Name",
        "behaviour": "Behavioural Pattern",
        "customer_count": "Customers",
        "avg_purchases": "Avg Purchases",
        "avg_returns": "Avg Returns",
        "avg_return_rate": "Avg Return Rate",
        "avg_purchase_price": "Avg Item Price ($)",
        "avg_purchase_frequency": "Orders / Month",
        "avg_categories": "Avg Categories",
        "strategy": "Recommended E-Commerce Business Action",
    })
    st.dataframe(seg_table, width="stretch", hide_index=True)

    st.markdown("##### Cluster Visualisation & K-Means Evaluation (Elbow Method & Silhouette Score)")
    st.image("static/plots/clustering_profile_bars.png", caption="Segment Comparison: Customer Count, Average Return Rate, and Average Purchase Value", width="stretch")

    c_vis1, c_vis2 = st.columns(2)
    with c_vis1:
        st.image("static/plots/clustering_scatter_pca.png", caption="Behavioural Clusters: Purchases vs Return Rate & 2D PCA Projection", width="stretch")
    with c_vis2:
        st.image("static/plots/clustering_elbow_silhouette.png", caption=f"Elbow Method (WCSS Inertia) & Silhouette Score Evaluation (k=4 Silhouette = {seg_meta['silhouette_score_k4']:.3f})", width="stretch")

# ==============================================================================
# PAGE 5: DATA ANALYTICS & RELATIONAL DATABASE EXPLORER (Phase 8 Page 5 & Section 5)
# ==============================================================================
elif page == "5. Data Analytics & Database Explorer":
    st.markdown("#### Page 5: Cross-Category Data Analytics, Fairness Check & Relational Database")

    tab_analytics, tab_db, tab_explorer = st.tabs([
        "📊 Category, Brand & Monthly Return Analytics",
        "🗄️ Relational Database Tables (Section 5)",
        "🔍 Feature-Engineered Dataset Explorer",
    ])

    with tab_analytics:
        fe_df, _ = load_datasets()
        a_col1, a_col2 = st.columns(2)
        with a_col1:
            st.markdown("##### Brand Return Rate & Price Comparison")
            brand_df = pd.DataFrame(eda["brand_stats"])
            brand_df["return_rate"] = (brand_df["return_rate"] * 100).round(1)
            brand_df["avg_price"] = brand_df["avg_price"].round(2)
            st.dataframe(
                brand_df.rename(columns={"brand": "Brand", "return_rate": "Return Rate (%)", "count": "Total Items", "avg_price": "Avg Sale Price ($)"}),
                width="stretch",
                hide_index=True,
            )

        with a_col2:
            st.markdown("##### Traffic Source & Acquisition Channel Return Analysis")
            traffic_df = pd.DataFrame(eda["traffic_stats"])
            traffic_df["return_rate"] = (traffic_df["return_rate"] * 100).round(1)
            st.dataframe(
                traffic_df.rename(columns={"traffic_source": "Traffic Source", "return_rate": "Return Rate (%)", "count": "Total Items"}),
                width="stretch",
                hide_index=True,
            )

            st.markdown("##### Demographic Fairness & Subgroup Audit (Section 9.5)")
            gender_audit = (
                fe_df.groupby("gender")
                .agg(items=("returned", "count"), actual_return_rate=("returned", "mean"), avg_price=("sale_price", "mean"))
                .reset_index()
            )
            gender_audit["actual_return_rate"] = (gender_audit["actual_return_rate"] * 100).round(2).astype(str) + "%"
            gender_audit["avg_price"] = "$" + gender_audit["avg_price"].round(2).astype(str)
            st.dataframe(gender_audit, width="stretch", hide_index=True)

        st.markdown("##### Monthly Return Rate Trend")
        monthly_df = pd.DataFrame(eda["monthly_stats"])
        monthly_df["return_rate_pct"] = (monthly_df["return_rate"] * 100).round(1)
        st.line_chart(monthly_df.set_index("year_month")["return_rate_pct"], height=260)

    with tab_db:
        st.markdown("##### Section 5: Relational Database Storage (`data/noreturns.db` & `data/powerbi/*.csv`)")
        st.write(
            "Model predictions are stored separately from actual transaction outcomes in the `predictions` table "
            "alongside `customers`, `products`, `customer_segments`, and `model_metrics`. All 5 tables are also exported to `data/powerbi/` for direct Power BI import."
        )
        db_counts = meta.get("database_counts", {})
        db_c1, db_c2, db_c3, db_c4, db_c5 = st.columns(5)
        db_c1.metric("customers table", f"{db_counts.get('customers', 850):,} rows")
        db_c2.metric("products table", f"{db_counts.get('products', 400):,} rows")
        db_c3.metric("customer_segments", f"{db_counts.get('customer_segments', 850):,} rows")
        db_c4.metric("model_metrics", f"{db_counts.get('model_metrics', 4):,} rows")
        preds_live_df = query_table("predictions", limit=100)
        db_c5.metric("predictions table", f"{len(preds_live_df):,} rows")

        selected_table = st.selectbox(
            "Inspect Relational Database Table (`SELECT * FROM ...`)",
            ["predictions", "customer_segments", "model_metrics", "customers", "products"],
        )
        table_df = query_table(selected_table, limit=150)
        st.dataframe(table_df, width="stretch", hide_index=True)

    with tab_explorer:
        fe_df, _ = load_datasets()
        st.write(f"Exploring **{len(fe_df):,} mature transactions** across all **{len(FEATURE_COLUMNS)} pre-purchase engineered features**:")
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            cat_filter = st.multiselect("Filter by Product Category", sorted(fe_df["category"].unique()), default=[])
        with filter_col2:
            ret_filter = st.selectbox("Filter by Return Outcome", ["All", "Returned (1)", "Not Returned (0)"])

        view_df = fe_df.copy()
        if cat_filter:
            view_df = view_df[view_df["category"].isin(cat_filter)]
        if ret_filter == "Returned (1)":
            view_df = view_df[view_df["returned"] == 1]
        elif ret_filter == "Not Returned (0)":
            view_df = view_df[view_df["returned"] == 0]

        st.dataframe(view_df.head(200), width="stretch", hide_index=True)
