"""
Phase 7: Customer Behavioural Segmentation (Unsupervised Learning with K-Means)
Aggregates customer-level historical metrics using a consistent observation cutoff:
- total_purchases
- total_returns
- return_rate
- average_price
- purchase_frequency
- num_categories_purchased

Applies StandardScaler + K-Means (k=4), evaluates Elbow Method (Inertia) & Silhouette Score
across k=2..8, generates cluster profile interpretations, exports visualisations, and saves
`models/clustering_model.pkl` and `models/clustering_scaler.pkl`.
"""
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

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

CLUSTERING_FEATURES = [
    "total_purchases",
    "total_returns",
    "return_rate",
    "average_price",
    "purchase_frequency",
    "num_categories_purchased",
]


def assign_segment_labels(profile_df: pd.DataFrame) -> dict:
    """
    Maps the 4 discovered clusters to meaningful behavioral personas based on
    their centroid profiles (purchase volume & return rate), matching Section 7.3:
    - Loyal Customers (Frequent purchases, low returns)
    - Frequent Returners / Serial Bracketers (Frequent purchases, high returns)
    - Occasional Customers (Infrequent purchases, low returns)
    - High-Risk Occasional Customers (Infrequent purchases, high returns)
    """
    median_purch = profile_df["total_purchases"].median()
    median_ret = profile_df["return_rate"].median()

    # Sort by return_rate and total_purchases to deterministically assign the 4 personas
    sorted_ret = profile_df.sort_values("return_rate").index.tolist()
    low_ret_clusters = sorted_ret[:2]
    high_ret_clusters = sorted_ret[2:]

    # Among low return rate clusters, higher purchases = Loyal Customers, lower = Occasional Customers
    if profile_df.loc[low_ret_clusters[0], "total_purchases"] >= profile_df.loc[low_ret_clusters[1], "total_purchases"]:
        loyal_id, occasional_id = low_ret_clusters[0], low_ret_clusters[1]
    else:
        loyal_id, occasional_id = low_ret_clusters[1], low_ret_clusters[0]

    # Among high return rate clusters, higher purchases = Frequent Returners, lower = High-Risk Occasional
    if profile_df.loc[high_ret_clusters[0], "total_purchases"] >= profile_df.loc[high_ret_clusters[1], "total_purchases"]:
        freq_ret_id, high_risk_occ_id = high_ret_clusters[0], high_ret_clusters[1]
    else:
        freq_ret_id, high_risk_occ_id = high_ret_clusters[1], high_ret_clusters[0]

    return {
        int(loyal_id): {
            "name": "Loyal Customers",
            "behaviour": "Frequent purchases, low return rate",
            "strategy": "Reward with VIP loyalty tiers, free expedited shipping, and early product drops.",
            "color": "#3fb950",
        },
        int(freq_ret_id): {
            "name": "Frequent Returners (Serial Bracketers)",
            "behaviour": "Frequent purchases, high return rate",
            "strategy": "Provide AI virtual fit/sizing assistants at checkout and incentivize store-credit exchanges.",
            "color": "#f85149",
        },
        int(occasional_id): {
            "name": "Occasional Low-Risk Shoppers",
            "behaviour": "Infrequent purchases, low return rate",
            "strategy": "Send personalized re-engagement promotions and cross-category bundle discounts.",
            "color": "#58a6ff",
        },
        int(high_risk_occ_id): {
            "name": "High-Risk Occasional Returners",
            "behaviour": "Infrequent purchases, high return rate",
            "strategy": "Display verified fit reviews, detailed garment measurements, and gentle return reminders.",
            "color": "#d29922",
        },
    }


def run_customer_segmentation(
    fe_csv_path: str = "data/processed/feature_engineered.csv",
    out_csv_path: str = "data/processed/customer_segments.csv",
    models_dir: str = "models",
    plots_dir: str = "static/plots",
) -> dict:
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    df = pd.read_csv(fe_csv_path)
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    df["account_created_at"] = pd.to_datetime(df["account_created_at"])

    # Consistent observation cutoff (max date in dataset)
    cutoff_date = df["purchase_date"].max()

    # Build customer-level historical aggregates (Phase 7.1)
    cust_df = (
        df.groupby("user_id")
        .agg(
            total_purchases=("item_id", "count"),
            total_returns=("returned", "sum"),
            return_rate=("returned", "mean"),
            average_price=("sale_price", "mean"),
            total_spend=("sale_price", "sum"),
            num_categories_purchased=("category", "nunique"),
            account_created_at=("account_created_at", "first"),
            age=("age", "first"),
            gender=("gender", "first"),
            country=("country", "first"),
            traffic_source=("traffic_source", "first"),
        )
        .reset_index()
    )

    tenure_months = np.maximum((cutoff_date - cust_df["account_created_at"]).dt.days / 30.0, 0.5)
    cust_df["purchase_frequency"] = (cust_df["total_purchases"] / tenure_months).round(4)
    cust_df["return_rate"] = cust_df["return_rate"].round(4)
    cust_df["average_price"] = cust_df["average_price"].round(2)
    cust_df["total_spend"] = cust_df["total_spend"].round(2)

    X_raw = cust_df[CLUSTERING_FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Phase 7.4: Evaluate Elbow Method (Inertia) & Silhouette Score across k = 2..8
    k_values = list(range(2, 9))
    inertias = []
    silhouettes = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_k = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, labels_k)))

    # Fit primary K-Means model with n_clusters=4 (Phase 7.2)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cust_df["segment_id"] = kmeans.fit_predict(X_scaled)
    sil_k4 = float(silhouette_score(X_scaled, cust_df["segment_id"]))

    # Profile clusters and assign meaningful interpretations
    profile_means = cust_df.groupby("segment_id")[CLUSTERING_FEATURES].mean()
    persona_map = assign_segment_labels(profile_means)

    cust_df["segment_name"] = cust_df["segment_id"].map(lambda s: persona_map[int(s)]["name"])
    cust_df["segment_behaviour"] = cust_df["segment_id"].map(lambda s: persona_map[int(s)]["behaviour"])
    cust_df["business_strategy"] = cust_df["segment_id"].map(lambda s: persona_map[int(s)]["strategy"])
    cust_df["cluster_date"] = str(cutoff_date.date())

    # 2D PCA coordinates for cluster visualization
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    cust_df["pca_1"] = coords[:, 0].round(4)
    cust_df["pca_2"] = coords[:, 1].round(4)

    # Save customer segments CSV & trained artifacts
    cust_df.to_csv(out_csv_path, index=False)
    joblib.dump(kmeans, os.path.join(models_dir, "clustering_model.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "clustering_scaler.pkl"))

    # =========================================================================
    # Generate Phase 7 Visualisations
    # =========================================================================
    # 1. Elbow Method & Silhouette Score Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(k_values, inertias, marker="o", color="#58a6ff", linewidth=2.2)
    ax1.axvline(4, linestyle="--", color="#f78166", label="Selected k = 4")
    ax1.set_title("Elbow Method — Inertia (WCSS) vs Number of Clusters (k)", fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax1.legend(facecolor="#161b22", edgecolor="#30363d")
    ax1.grid(linestyle="--", alpha=0.4)

    ax2.plot(k_values, silhouettes, marker="s", color="#3fb950", linewidth=2.2)
    ax2.axvline(4, linestyle="--", color="#f78166", label=f"k = 4 (Silhouette = {sil_k4:.3f})")
    ax2.set_title("Silhouette Score vs Number of Clusters (k)", fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Mean Silhouette Coefficient")
    ax2.legend(facecolor="#161b22", edgecolor="#30363d")
    ax2.grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "clustering_elbow_silhouette.png"), dpi=150)
    plt.close()

    # 2. Cluster Scatter Visualization (Purchases vs Return Rate & 2D PCA Projection)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for seg_id, p_info in persona_map.items():
        sub = cust_df[cust_df["segment_id"] == seg_id]
        ax1.scatter(
            sub["total_purchases"],
            sub["return_rate"] * 100,
            label=f"Seg {seg_id}: {p_info['name']} (n={len(sub)})",
            color=p_info["color"],
            alpha=0.75,
            s=42,
            edgecolors="#0e1117",
            linewidth=0.4,
        )
        ax2.scatter(
            sub["pca_1"],
            sub["pca_2"],
            label=f"Seg {seg_id}: {p_info['name']}",
            color=p_info["color"],
            alpha=0.75,
            s=42,
            edgecolors="#0e1117",
            linewidth=0.4,
        )

    ax1.set_title("Customer Behavioural Segments: Total Purchases vs Return Rate", fontweight="bold")
    ax1.set_xlabel("Total Completed Purchases")
    ax1.set_ylabel("Historical Return Rate (%)")
    ax1.legend(loc="upper right", facecolor="#161b22", edgecolor="#30363d", fontsize=8.5)
    ax1.grid(linestyle="--", alpha=0.4)

    ax2.set_title(f"2D PCA Cluster Projection ({pca.explained_variance_ratio_.sum():.1%} Variance Explained)", fontweight="bold")
    ax2.set_xlabel("Principal Component 1 (Purchase Volume & Frequency)")
    ax2.set_ylabel("Principal Component 2 (Return Intensity & Price)")
    ax2.legend(loc="upper right", facecolor="#161b22", edgecolor="#30363d", fontsize=8.5)
    ax2.grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "clustering_scatter_pca.png"), dpi=150)
    plt.close()

    # 3. Cluster Profiling Bar Charts (Customer Count, Return Rate, Avg Order Value by Segment)
    summary_rows = []
    for seg_id in sorted(persona_map.keys()):
        sub = cust_df[cust_df["segment_id"] == seg_id]
        p_info = persona_map[seg_id]
        summary_rows.append({
            "segment_id": int(seg_id),
            "segment_name": p_info["name"],
            "behaviour": p_info["behaviour"],
            "strategy": p_info["strategy"],
            "color": p_info["color"],
            "customer_count": int(len(sub)),
            "customer_share": round(float(len(sub) / len(cust_df)), 4),
            "avg_purchases": round(float(sub["total_purchases"].mean()), 2),
            "avg_returns": round(float(sub["total_returns"].mean()), 2),
            "avg_return_rate": round(float(sub["return_rate"].mean()), 4),
            "avg_purchase_price": round(float(sub["average_price"].mean()), 2),
            "avg_total_spend": round(float(sub["total_spend"].mean()), 2),
            "avg_purchase_frequency": round(float(sub["purchase_frequency"].mean()), 3),
            "avg_categories": round(float(sub["num_categories_purchased"].mean()), 2),
        })

    seg_summary_df = pd.DataFrame(summary_rows)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    colors = seg_summary_df["color"].tolist()
    short_names = [f"Seg {r['segment_id']}\n{r['segment_name'].split(' (')[0]}" for r in summary_rows]

    # Plot A: Number of Customers
    bars0 = axes[0].bar(short_names, seg_summary_df["customer_count"], color=colors, width=0.55)
    for b in bars0:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 6, f"{int(h)}", ha="center", color="#e6edf3", fontweight="bold")
    axes[0].set_title("Customers per Segment", fontweight="bold")
    axes[0].set_ylabel("Number of Customers")
    axes[0].set_ylim(0, seg_summary_df["customer_count"].max() * 1.18)
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Plot B: Average Return Rate (%)
    bars1 = axes[1].bar(short_names, seg_summary_df["avg_return_rate"] * 100, color=colors, width=0.55)
    for b in bars1:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", color="#e6edf3", fontweight="bold")
    axes[1].set_title("Average Return Rate by Segment", fontweight="bold")
    axes[1].set_ylabel("Return Rate (%)")
    axes[1].set_ylim(0, (seg_summary_df["avg_return_rate"].max() * 100) * 1.18)
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # Plot C: Average Purchase Value ($ USD)
    bars2 = axes[2].bar(short_names, seg_summary_df["avg_purchase_price"], color=colors, width=0.55)
    for b in bars2:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 1.5, f"${h:.1f}", ha="center", color="#e6edf3", fontweight="bold")
    axes[2].set_title("Avg Item Purchase Value ($)", fontweight="bold")
    axes[2].set_ylabel("Average Price ($ USD)")
    axes[2].set_ylim(0, seg_summary_df["avg_purchase_price"].max() * 1.18)
    axes[2].tick_params(axis="x", labelsize=8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "clustering_profile_bars.png"), dpi=150)
    plt.close()

    return {
        "n_clusters": 4,
        "total_customers_clustered": int(len(cust_df)),
        "silhouette_score_k4": round(sil_k4, 4),
        "inertia_k4": round(float(kmeans.inertia_), 2),
        "elbow_k_values": k_values,
        "elbow_inertias": [round(x, 2) for x in inertias],
        "elbow_silhouettes": [round(x, 4) for x in silhouettes],
        "segments": summary_rows,
        "persona_map": {str(k): v for k, v in persona_map.items()},
    }


def predict_customer_segment(
    total_purchases: int,
    total_returns: int,
    average_price: float,
    customer_tenure_days: int,
    num_categories: int,
    scaler,
    kmeans_model,
    persona_map: dict,
) -> dict:
    """Predicts which behavioural segment a customer belongs to given their history."""
    eff_purch = max(int(total_purchases), 1)
    eff_ret = min(max(int(total_returns), 0), eff_purch)
    ret_rate = eff_ret / eff_purch if total_purchases > 0 else 0.0
    tenure_months = max(customer_tenure_days / 30.0, 0.5)
    freq = total_purchases / tenure_months

    row = pd.DataFrame([{
        "total_purchases": total_purchases,
        "total_returns": eff_ret,
        "return_rate": ret_rate,
        "average_price": average_price,
        "purchase_frequency": freq,
        "num_categories_purchased": max(int(num_categories), 1),
    }])[CLUSTERING_FEATURES]

    scaled = scaler.transform(row)
    seg_id = int(kmeans_model.predict(scaled)[0])
    p_info = persona_map[str(seg_id)]
    return {
        "segment_id": seg_id,
        "segment_name": p_info["name"],
        "behaviour": p_info["behaviour"],
        "strategy": p_info["strategy"],
        "color": p_info["color"],
    }


if __name__ == "__main__":
    res = run_customer_segmentation()
    print(f"Clustered {res['total_customers_clustered']} customers into 4 segments (Silhouette: {res['silhouette_score_k4']:.4f})")
    for s in res["segments"]:
        print(f"  Segment {s['segment_id']} ({s['segment_name']}): {s['customer_count']} customers | Return Rate: {s['avg_return_rate']:.1%}")
