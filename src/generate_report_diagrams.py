"""
Generates clean, high-resolution publication-grade architecture and methodology
diagrams for the NoReturns RVCE Project Report (stored in static/report_assets/).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#eef5ff", edgecolor="#1b4f72", title_color="#0d2b45"):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.8, color="#333333")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.6, shrinkA=2, shrinkB=2),
    )


def generate_methodology_diagram(out_path="static/report_assets/fig_methodology.png"):
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    ax.text(5.0, 4.55, "NoReturns End-to-End Machine Learning & Explainability Methodology",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1b365d")

    # Top Row (Phases 1 to 4)
    draw_box(ax, 0.2, 2.75, 2.1, 1.25, "1. Data Acquisition", "TheLook eCommerce\n(users, orders, items,\nproducts: 11,935 rows)", "#e8f4fd", "#1f618d")
    draw_box(ax, 2.7, 2.75, 2.1, 1.25, "2. Preprocessing", "Filter Mature Outcomes\nStrip PII & Leakage\n(10,513 clean rows)", "#e8f4fd", "#1f618d")
    draw_box(ax, 5.2, 2.75, 2.1, 1.25, "3. Feature Engg.", "25 Pre-Purchase Features\nChronological Expanding\nReturn Rates (No Leak)", "#e8f8f5", "#117864")
    draw_box(ax, 7.7, 2.75, 2.1, 1.25, "4. Chronological Split", "70% Train (7,359)\n15% Val (1,577)\n15% Test (1,577)", "#fef9e7", "#b7950b")

    draw_arrow(ax, 2.32, 3.38, 2.68, 3.38)
    draw_arrow(ax, 4.82, 3.38, 5.18, 3.38)
    draw_arrow(ax, 7.32, 3.38, 7.68, 3.38)

    # Connector down
    draw_arrow(ax, 8.75, 2.73, 8.75, 2.02)

    # Bottom Row (Phases 5 to 8 right-to-left)
    draw_box(ax, 7.7, 0.75, 2.1, 1.25, "5. Classification", "LR, Decision Tree,\nRandom Forest, XGBoost\n(Best ROC-AUC: 0.831)", "#fdedec", "#922b21")
    draw_box(ax, 5.2, 0.75, 2.1, 1.25, "6. SHAP Explainability", "shap.TreeExplainer\nGlobal Beeswarm & Bar\nLocal Waterfall Plots", "#f5eef8", "#6c3483")
    draw_box(ax, 2.7, 0.75, 2.1, 1.25, "7. K-Means Clustering", "4 Customer Segments\n808 Active Customers\n(Silhouette: 0.3146)", "#eafaf1", "#1e8449")
    draw_box(ax, 0.2, 0.75, 2.1, 1.25, "8. App & Database", "5-Page Streamlit UI\nSQLite (5 Tables) &\nPower BI CSV Exports", "#ebf5fb", "#1b4f72")

    draw_arrow(ax, 7.68, 1.38, 7.32, 1.38)
    draw_arrow(ax, 5.18, 1.38, 4.82, 1.38)
    draw_arrow(ax, 2.68, 1.38, 2.32, 1.38)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_architecture_diagram(out_path="static/report_assets/fig_architecture.png"):
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    ax.text(5.0, 5.55, "NoReturns Multi-Layer System Architecture",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1b365d")

    # Layer 1: Data Layer
    ax.add_patch(patches.Rectangle((0.2, 4.15), 9.6, 1.12, facecolor="#f4f6f7", edgecolor="#bdc3c7", lw=1.2))
    ax.text(0.35, 5.08, "DATA & STORAGE LAYER", fontsize=8.5, fontweight="bold", color="#566573")
    draw_box(ax, 0.45, 4.25, 2.7, 0.72, "Raw TheLook Schema", "users, products, orders, order_items", "#ffffff", "#2e86c1")
    draw_box(ax, 3.65, 4.25, 2.7, 0.72, "Processed Feature Store", "cleaned & 25-feature CSV datasets", "#ffffff", "#2e86c1")
    draw_box(ax, 6.85, 4.25, 2.7, 0.72, "Relational DB & BI Exports", "data/noreturns.db (5 tables) + CSVs", "#ffffff", "#2e86c1")
    draw_arrow(ax, 3.17, 4.61, 3.63, 4.61)
    draw_arrow(ax, 6.37, 4.61, 6.83, 4.61)

    # Layer 2: ML & Intelligence Layer
    ax.add_patch(patches.Rectangle((0.2, 2.35), 9.6, 1.48, facecolor="#f8f9f9", edgecolor="#bdc3c7", lw=1.2))
    ax.text(0.35, 3.64, "MACHINE LEARNING & EXPLAINABLE AI ENGINE (OFFLINE TRAINING + PERSISTENCE)", fontsize=8.5, fontweight="bold", color="#566573")
    draw_box(ax, 0.45, 2.50, 2.7, 0.98, "Preprocessing Pipeline", "StandardScaler + OneHotEncoder\n(preprocessing_pipeline.pkl)", "#fef9e7", "#b7950b")
    draw_box(ax, 3.65, 2.50, 2.7, 0.98, "Supervised Classifiers", "XGBoost, RF, LR, Decision Tree\n(return_model.pkl)", "#fdedec", "#922b21")
    draw_box(ax, 6.85, 2.50, 2.7, 0.98, "SHAP & K-Means Engine", "TreeExplainer + KMeans(k=4)\n(clustering_model.pkl)", "#f5eef8", "#6c3483")
    draw_arrow(ax, 3.17, 2.99, 3.63, 2.99)
    draw_arrow(ax, 6.37, 2.99, 6.83, 2.99)

    # Vertical connections Layer 1 -> Layer 2
    draw_arrow(ax, 5.0, 4.23, 5.0, 3.50)

    # Layer 3: Presentation & Application Layer
    ax.add_patch(patches.Rectangle((0.2, 0.35), 9.6, 1.65, facecolor="#eaf2f8", edgecolor="#5499c7", lw=1.4))
    ax.text(0.35, 1.80, "PRESENTATION & REAL-TIME INFERENCE LAYER (STREAMLIT WEB APPLICATION — app.py)", fontsize=8.5, fontweight="bold", color="#1b4f72")
    draw_box(ax, 0.40, 0.52, 1.75, 1.08, "Page 1\nOverview", "KPIs, EDA Plots,\nHigh-Risk Table", "#ffffff", "#1f618d")
    draw_box(ax, 2.30, 0.52, 1.75, 1.08, "Page 2\nLive Predictor", "Checkout Form,\nLive SHAP, Seg ID", "#ffffff", "#1f618d")
    draw_box(ax, 4.20, 0.52, 1.75, 1.08, "Page 3\nModel & SHAP", "ROC/PR Curves,\nGlobal Beeswarm", "#ffffff", "#1f618d")
    draw_box(ax, 6.10, 0.52, 1.75, 1.08, "Page 4\nSegmentation", "4 Personas, PCA,\nElbow/Silhouette", "#ffffff", "#1f618d")
    draw_box(ax, 8.00, 0.52, 1.75, 1.08, "Page 5\nAnalytics & DB", "Fairness Audit,\nSQL Table Viewer", "#ffffff", "#1f618d")

    # Vertical connections Layer 2 -> Layer 3
    draw_arrow(ax, 5.0, 2.48, 5.0, 2.02)
    draw_arrow(ax, 8.2, 2.48, 8.2, 2.02)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


if __name__ == "__main__":
    os.makedirs("static/report_assets", exist_ok=True)
    generate_methodology_diagram()
    generate_architecture_diagram()
    print("Generated methodology and architecture diagrams in static/report_assets/")
