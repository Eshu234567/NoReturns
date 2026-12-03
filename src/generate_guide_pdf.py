"""
Generates a comprehensive, well-formatted PDF Guide (`NoReturns_Phase1_Presentation_Guide.pdf`)
covering:
1. Why the Frontend runs immediately without re-running the Backend (Model Persistence via Joblib)
2. All Software Tools & Libraries Used and Their Functions
3. Dataset Architecture (TheLook eCommerce Schema & Leakage-Free Engineering)
4. What Each Program File & Directory Does
5. Detailed Walkthrough of All 5 UI Tabs
6. Complete Professor Presentation Pitch & Viva Q&A Cheat Sheet
"""
import fitz  # PyMuPDF


def build_presentation_pdf(out_path: str = "NoReturns_Phase1_Presentation_Guide.pdf"):
    doc = fitz.open()

    # HTML/CSS content rendered across pages via Story API in PyMuPDF
    html_content = """
    <html>
    <head>
    <style>
        body {
            font-family: Helvetica, Arial, sans-serif;
            font-size: 10.2pt;
            line-height: 1.45;
            color: #1f2328;
        }
        h1 {
            font-size: 20pt;
            color: #0d1117;
            border-bottom: 2px solid #0969da;
            padding-bottom: 6px;
            margin-top: 0px;
            margin-bottom: 8px;
        }
        .subtitle {
            font-size: 11.5pt;
            color: #57606a;
            font-weight: bold;
            margin-bottom: 14px;
        }
        h2 {
            font-size: 13.5pt;
            color: #0969da;
            margin-top: 16px;
            margin-bottom: 6px;
        }
        h3 {
            font-size: 11pt;
            color: #24292f;
            margin-top: 10px;
            margin-bottom: 4px;
        }
        p {
            margin-top: 4px;
            margin-bottom: 8px;
        }
        ul, ol {
            margin-top: 4px;
            margin-bottom: 8px;
            padding-left: 18px;
        }
        li {
            margin-bottom: 4px;
        }
        .box {
            background-color: #f6f8fa;
            padding: 10px;
            margin-top: 8px;
            margin-bottom: 10px;
        }
        .pitch-box {
            background-color: #ddf4ff;
            padding: 10px;
            margin-top: 6px;
            margin-bottom: 10px;
        }
        code {
            font-family: Courier, monospace;
            color: #0550ae;
            font-size: 9.2pt;
        }
        table {
            width: 100%;
            margin-top: 6px;
            margin-bottom: 12px;
            font-size: 9.5pt;
        }
        th {
            background-color: #0d1117;
            color: #ffffff;
            text-align: left;
            padding: 6px;
        }
        td {
            padding: 5px 6px;
            background-color: #f6f8fa;
            vertical-align: top;
        }
    </style>
    </head>
    <body>

    <h1>NoReturns: E-Commerce Return Intelligence</h1>
    <div class="subtitle">Phase 1 Architecture, Codebase Guide, UI Walkthrough &amp; Professor Presentation Pitch</div>

    <h2>1. How Can the Frontend Run Without You Running the Backend First?</h2>
    <div class="box">
        <p><b>Short Answer:</b> Because the backend pipeline (<code>src/train_and_shap.py</code>) was already executed during setup, and it saved all generated datasets, trained machine learning models (<code>.pkl</code> files), evaluation metrics (<code>.json</code>), and EDA/SHAP charts (<code>.png</code>) permanently onto your disk!</p>
    </div>
    <p>In production AIML systems, training and inference (the UI) are decoupled using <b>Model Persistence (Joblib)</b>:</p>
    <ol>
        <li><b>Offline Training Stage (Already Run &amp; Saved on Disk):</b> When <code>python -m src.train_and_shap</code> was executed, it generated the raw CSVs in <code>data/raw/</code>, cleaned and engineered features in <code>data/processed/</code>, trained all 4 machine learning algorithms, and serialized (saved) the trained model weights into the <code>models/</code> folder as binary pickle files (<code>return_model.pkl</code>, <code>xgboost_model.pkl</code>, <code>random_forest_model.pkl</code>, <code>logistic_regression_model.pkl</code>, <code>decision_tree_model.pkl</code>, and <code>preprocessing_pipeline.pkl</code>).</li>
        <li><b>Real-Time Inference Stage (When You Launch the UI):</b> When you run <code>run_ui.bat</code> or <code>streamlit run app.py</code>, Streamlit does <b>not</b> need to re-train the models from scratch (which would waste 30+ seconds every time you open the website). Instead, <code>app.py</code> uses <code>joblib.load("models/...")</code> to load the already-trained models into memory in less than 0.2 seconds.</li>
        <li><b>Live Predictions On-The-Fly:</b> When you or your professor change a slider or dropdown in Tab 2 and click <b>Predict</b>, <code>app.py</code> runs your new inputs through the loaded <code>preprocessing_pipeline.pkl</code>, queries the loaded models for live probability predictions, and calls <code>shap.TreeExplainer</code> in real time to draw a brand-new SHAP Waterfall plot for that exact customer and item.</li>
        <li><b>Can You Re-Run the Backend Whenever You Want?</b> Yes! Anytime you want to regenerate the dataset or retrain the models from scratch in front of your professor, just run: <code>python -m src.train_and_shap</code>.</li>
    </ol>

    <h2>2. Software Tools &amp; Libraries Used and Their Functions</h2>
    <table>
        <tr>
            <th width="22%">Tool / Library</th>
            <th width="23%">Role in Stack</th>
            <th width="55%">Exact Function in NoReturns</th>
        </tr>
        <tr>
            <td><b>Python (3.14)</b></td>
            <td>Core Language</td>
            <td>Powers data engineering, feature pipelines, ML model training, SHAP explainability, and the Streamlit web application.</td>
        </tr>
        <tr>
            <td><b>Pandas &amp; NumPy</b></td>
            <td>Data Processing &amp; Feature Engineering</td>
            <td>Relational table joins (<code>users</code>, <code>orders</code>, <code>order_items</code>, <code>products</code>), missing value imputation, date parsing, and strictly chronological cumulative window calculations for historical return rates.</td>
        </tr>
        <tr>
            <td><b>Scikit-Learn</b></td>
            <td>Machine Learning &amp; Preprocessing</td>
            <td>Provides <code>ColumnTransformer</code>, <code>StandardScaler</code>, <code>OneHotEncoder</code>, and three benchmark models: <b>Logistic Regression</b>, <b>Decision Tree</b>, and <b>Random Forest</b>, plus evaluation metrics (ROC-AUC, PR-AUC, F1, Precision, Recall, Brier Score, Confusion Matrix).</td>
        </tr>
        <tr>
            <td><b>XGBoost</b></td>
            <td>Gradient Boosted Decision Trees</td>
            <td>Our primary high-performance tabular classifier (<code>XGBClassifier</code>). Captures nonlinear interactions (e.g., high price + multi-item basket + high historical return rate) and achieves our top <b>ROC-AUC of 0.8310</b>.</td>
        </tr>
        <tr>
            <td><b>SHAP</b></td>
            <td>Explainable AI (XAI)</td>
            <td>Uses game-theoretic Shapley values (<code>shap.TreeExplainer</code>) to break down any prediction into exact positive (risk-increasing) and negative (risk-decreasing) feature contributions globally and per transaction.</td>
        </tr>
        <tr>
            <td><b>Matplotlib &amp; Seaborn</b></td>
            <td>Scientific Visualisation</td>
            <td>Generates dark-themed EDA plots (return distribution, category return rates, feature correlation heatmap, sale price KDE density) and ROC / Precision-Recall comparison curves.</td>
        </tr>
        <tr>
            <td><b>Joblib</b></td>
            <td>Model Persistence</td>
            <td>Serializes and deserializes trained models and feature transformation pipelines (<code>.pkl</code> files) so the UI loads instantaneously without retraining.</td>
        </tr>
        <tr>
            <td><b>Streamlit</b></td>
            <td>Interactive Web Frontend</td>
            <td>Turns <code>app.py</code> into an interactive browser dashboard where users can inspect analytics, tweak customer/product features, get live return probabilities, and view live SHAP waterfall explanations.</td>
        </tr>
    </table>

    <h2>3. Dataset Architecture &amp; Leakage-Free Design</h2>
    <p><b>Dataset Used: TheLook eCommerce Dataset Schema (Google BigQuery Public Dataset Standard)</b></p>
    <ul>
        <li><b>Relational Tables (<code>data/raw/</code>):</b>
            <ul>
                <li><code>users.csv</code> (850 customers): Customer demographics (<code>age</code>, <code>gender</code>, <code>country</code>, <code>traffic_source</code>, <code>created_at</code>).</li>
                <li><code>products.csv</code> (400 products): Product catalog across 15 apparel categories and 15 brands (<code>category</code>, <code>department</code>, <code>brand</code>, <code>retail_price</code>, <code>cost</code>).</li>
                <li><code>orders.csv</code> (6,800 orders): Order-level metadata (<code>order_id</code>, <code>user_id</code>, <code>status</code>, <code>created_at</code>, <code>num_of_item</code>).</li>
                <li><code>order_items.csv</code> (11,935 line items): Individual purchased items with <code>sale_price</code>, <code>status</code>, and <code>returned_at</code>.</li>
            </ul>
        </li>
        <li><b>Target Variable Definition:</b> <code>returned = 1</code> if <code>returned_at</code> is not null, else <code>0</code>.</li>
        <li><b>Mature Outcome Filtering:</b> Only transactions with mature outcomes (<code>Complete</code> and <code>Returned</code>, totaling <b>10,513 items</b>) are included. Incomplete states (<code>Cancelled</code>, <code>Processing</code>, <code>Shipped</code>) are excluded so unshipped items are not falsely labeled as non-returns.</li>
        <li><b>Strict Data Leakage Prevention (Crucial AIML Rubric Point):</b>
            <ol>
                <li>Post-purchase columns (<code>returned_at</code>, <code>item_status</code>, <code>order_status</code>) are deleted immediately after constructing the target label.</li>
                <li>Customer behavioural features (<code>previous_purchases</code>, <code>previous_returns</code>, <code>historical_return_rate</code>, <code>average_purchase_price</code>) are calculated chronologically using cumulative sums shifted prior to the current order. A transaction never sees its own outcome or future returns.</li>
                <li>Model evaluation uses a <b>Chronological Split (70% Train / 15% Validation / 15% Test by purchase date)</b> rather than a random split, simulating real-world deployment on future orders.</li>
            </ol>
        </li>
    </ul>

    <h2>4. Project Folder Structure &amp; What Each Program File Does</h2>
    <table>
        <tr>
            <th width="34%">File / Path</th>
            <th width="66%">What It Does</th>
        </tr>
        <tr>
            <td><code>src/data_loader.py</code></td>
            <td><b>Phase 1 (Data Acquisition):</b> Generates and extracts the relational TheLook tables (<code>users</code>, <code>products</code>, <code>orders</code>, <code>order_items</code>) and merges them into <code>data/raw/thelook_consolidated_raw.csv</code>.</td>
        </tr>
        <tr>
            <td><code>src/preprocessing.py</code></td>
            <td><b>Phase 2 (Preprocessing):</b> Filters to mature transactions (Complete &amp; Returned), derives the binary target <code>returned</code>, strips PII and post-purchase leakage fields, imputes missing values, and exports <code>data/processed/cleaned_transactions.csv</code>.</td>
        </tr>
        <tr>
            <td><code>src/feature_engineering.py</code></td>
            <td><b>Phase 3 (Feature Engineering):</b> Computes 25 pre-purchase features including customer tenure, price markdown differences, profit margin ratios, and chronological expanding-window customer/category/brand historical return rates. Outputs <code>data/processed/feature_engineered.csv</code>.</td>
        </tr>
        <tr>
            <td><code>src/train_and_shap.py</code></td>
            <td><b>Phases 4, 5 &amp; 6 Orchestrator:</b> Runs the entire pipeline end-to-end. Generates the 4 EDA plots, performs the 70/15/15 chronological split, fits the <code>ColumnTransformer</code> pipeline, trains Logistic Regression, Decision Tree, Random Forest, and XGBoost, evaluates all metrics, runs <code>shap.TreeExplainer</code>, exports SHAP plots to <code>static/plots/</code>, and saves models to <code>models/</code>.</td>
        </tr>
        <tr>
            <td><code>app.py</code></td>
            <td><b>Interactive Frontend UI:</b> The 5-page Streamlit web application that loads the trained models and lets you explore analytics, run live return predictions, compare all 4 models, and generate live SHAP waterfall explanations.</td>
        </tr>
        <tr>
            <td><code>run_ui.bat</code></td>
            <td><b>One-Click Windows Launcher:</b> Starts the Streamlit server on <code>http://localhost:8501</code> with one double-click.</td>
        </tr>
        <tr>
            <td><code>notebooks/01_...ipynb</code><br/><code>notebooks/02_...ipynb</code><br/><code>notebooks/03_...ipynb</code></td>
            <td><b>Jupyter Notebooks:</b> Step-by-step interactive notebooks for inspecting Phase 1–2 (Data &amp; Cleaning), Phase 3–4 (Feature Engineering &amp; EDA), and Phase 5–6 (Model Evaluation &amp; SHAP).</td>
        </tr>
    </table>

    <h2>5. Purpose of Each Tab in the Streamlit UI</h2>
    <ol>
        <li><b>Tab 1: Overview &amp; Analytics Dashboard</b>
            <ul>
                <li>Displays top-level KPI cards: Total Mature Items (10,513), Overall Return Rate (~28.0%), Best Model ROC-AUC (0.831), and Unique Customers (850).</li>
                <li>Shows the 4 Phase-4 EDA visualisations: Binary Target Distribution, Category Return Percentages (showing Dresses, Swim, and Outerwear have the highest return rates while Socks &amp; Hosiery have the lowest), Feature Correlation Heatmap, and Sale Price Density by return outcome.</li>
                <li>Lists top high-risk transactions detected in the chronological test set.</li>
            </ul>
        </li>
        <li><b>Tab 2: Return Prediction &amp; Live SHAP (Your Main Live Demo Tab)</b>
            <ul>
                <li>Provides an interactive checkout simulator where you input pre-purchase product features (Category, Brand, Sale Price, Retail Price), customer &amp; basket context (Age, Gender, Country, Traffic Source, Basket Size), and historical customer behaviour (Previous Purchases, Previous Returns, Customer Tenure).</li>
                <li>Includes <b>Quick Scenario Presets</b> (High-Risk Serial Returner vs Moderate-Risk vs Low-Risk Loyal Customer) for rapid live testing during your presentation.</li>
                <li>Outputs: (a) Predicted Return Probability &amp; Risk Badge (High / Moderate / Low), (b) Top 8 SHAP contributing factors with exact log-odds impact and direction (red increases risk, green decreases risk), (c) Cross-Model Probability Consensus across all 4 trained algorithms simultaneously, and (d) a live <b>Individual SHAP Waterfall Plot</b>.</li>
            </ul>
        </li>
        <li><b>Tab 3: Model Comparison &amp; Evaluation</b>
            <ul>
                <li>Explains the chronological 70% Train / 15% Validation / 15% Test split date ranges.</li>
                <li>Presents the side-by-side benchmark table comparing <b>XGBoost</b>, <b>Logistic Regression</b>, <b>Random Forest</b>, and <b>Decision Tree</b> across Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Brier Score (probability calibration).</li>
                <li>Displays the combined ROC &amp; Precision-Recall curves and the 2x2 Confusion Matrices for all 4 algorithms.</li>
            </ul>
        </li>
        <li><b>Tab 4: Global SHAP Explainability</b>
            <ul>
                <li>Displays the global <b>SHAP Summary Beeswarm Plot</b> (showing both feature importance and how high/low feature values push return risk up or down).</li>
                <li>Displays the <b>SHAP Global Bar Plot</b> and top-15 Mean <code>|SHAP|</code> feature ranking table, proving that <code>historical_return_rate</code>, <code>category_return_rate</code>, <code>num_of_item</code> (basket size / bracketing), and <code>sale_price</code> are the dominant drivers of e-commerce returns.</li>
            </ul>
        </li>
        <li><b>Tab 5: Processed Dataset Explorer</b>
            <ul>
                <li>An interactive table allowing your professor to filter the 10,513 feature-engineered transactions by Product Category or Return Outcome and verify all 25 pre-purchase columns directly.</li>
            </ul>
        </li>
    </ol>

    <h2>6. Your Presentation Pitch for Your Professor Tomorrow</h2>
    <p>Follow this structured 4-minute script while clicking through the tabs:</p>

    <h3>Part 1: Problem Statement &amp; Core Value (45 seconds — Stay on Tab 1)</h3>
    <div class="pitch-box">
        <p>"Good morning/afternoon Professor. Our project is <b>NoReturns: Cross-Category E-Commerce Return Intelligence</b>. Product returns cost e-commerce retailers billions annually, especially in apparel where return rates exceed 25%. Most standard student projects treat return prediction as a basic black-box binary classifier and accidentally introduce data leakage. Our framework solves two real-world industry challenges before a customer even completes checkout:<br/>
        <b>First</b>, predicting the exact return probability using strictly pre-purchase product, basket, and historical behavioural features.<br/>
        <b>Second</b>, integrating <b>Explainable AI using SHAP</b> so the retailer knows <i>why</i> an item is high-risk—whether it's due to wardrobing/bracketing in large baskets, high category return rates, or the customer's historical return ratio."</p>
    </div>

    <h3>Part 2: Data Engineering &amp; Zero Data Leakage (60 seconds — Scroll Tab 1 &amp; Tab 5)</h3>
    <div class="pitch-box">
        <p>"For our dataset, we used the <b>TheLook eCommerce</b> relational schema containing linked customers, products, orders, and order items. To ensure methodological rigor, we enforced three anti-leakage safeguards:<br/>
        1. We filtered strictly to <b>10,513 mature transactions</b> (Completed and Returned) and excluded in-transit or cancelled orders so recent unreturned orders aren't mislabeled.<br/>
        2. We removed all post-purchase fields like <code>returned_at</code> and delivery status before training.<br/>
        3. Most importantly, when engineering our <b>25 features</b>—such as a customer's <code>historical_return_rate</code>, <code>previous_returns</code>, and <code>category_return_rate</code>—we used strictly chronological expanding windows shifted prior to the current order. A transaction only ever sees what the customer did in the past. Looking at our EDA on Tab 1, categories like Dresses (31%+), Swim, and Outerwear exhibit significantly higher return rates than basics like Socks &amp; Hosiery."</p>
    </div>

    <h3>Part 3: 4-Algorithm Comparison &amp; Chronological Validation (60 seconds — Switch to Tab 3)</h3>
    <div class="pitch-box">
        <p>"Next, on <b>Tab 3</b>, instead of a random train-test split—which leaks future shopping trends into the past—we used a strict <b>Chronological Split</b>: the earliest 70% of dates for training, the next 15% for validation, and the latest 15% for testing.<br/>
        Rather than assuming one algorithm is best, we benchmarked four distinct model families: <b>Logistic Regression</b> as our linear baseline, <b>Decision Tree</b> for rule interpretability, <b>Random Forest</b> for bagging ensemble stability, and <b>XGBoost</b> for gradient boosting.<br/>
        Because returns are an imbalanced class (~28%), we didn't rely on accuracy alone. We evaluated <b>ROC-AUC</b>, <b>PR-AUC</b>, <b>F1-Score</b>, and <b>Brier Score</b> for probability calibration. <b>XGBoost achieved our highest ROC-AUC of 0.8310</b>, closely followed by Random Forest and Logistic Regression, with well-calibrated probabilities (Brier Score of 0.1656)."</p>
    </div>

    <h3>Part 4: Global &amp; Live Individual SHAP Explainability Demo (75 seconds — Switch to Tab 4, then Tab 2)</h3>
    <div class="pitch-box">
        <p>"This brings us to our core differentiator for Phase 1: <b>Explainable AI with SHAP</b>.<br/>
        On <b>Tab 4</b>, our global SHAP Beeswarm and Bar plots from <code>shap.TreeExplainer</code> reveal that across the entire test set, the strongest drivers of return risk are the customer's chronological <code>historical_return_rate</code>, the product's <code>category_return_rate</code>, the order basket size (<code>num_of_item</code>, capturing multi-size bracketing behaviour), and <code>sale_price</code>.<br/>
        Finally, on <b>Tab 2</b>, we can test the model live at checkout. If I select our <b>High-Risk Scenario</b>—a customer with a 50% past return rate purchasing a $148 Dress in a 3-item basket—the model predicts an ~86% return probability. More importantly, the live <b>SHAP Waterfall Plot</b> on the right shows the exact log-odds breakdown: high historical return rate, high category risk, and multi-item basket push the risk up (in red), whereas if I switch to our <b>Low-Risk Scenario</b>, a loyal shopper buying Socks &amp; Hosiery drops to under 6% return risk.<br/>
        For Phase 2, we will extend this pipeline with K-Means customer behavioural segmentation and database integration."</p>
    </div>

    <h2>7. Quick Viva Q&amp;A Cheat Sheet (Likely Questions from Your Professor)</h2>
    <ul>
        <li><b>Q: How did you prevent data leakage when calculating a customer's historical return rate?</b><br/>
        <b>A:</b> If you calculate a customer's return rate across the whole dataset at once, their current order's return outcome leaks into their feature! Instead, in <code>src/feature_engineering.py</code>, we sorted all transactions chronologically by <code>purchase_date</code> and used cumulative sums minus the current row (<code>cumsum() - current_row</code>) divided by <code>cumcount()</code>. Plus, we used a chronological 70/15/15 train/val/test split.</li>
        <li><b>Q: Why did you evaluate PR-AUC and Brier Score in addition to Accuracy and ROC-AUC?</b><br/>
        <b>A:</b> Since only ~28% of items are returned, a naive model predicting 'No Return' every time would get 72% accuracy. <b>PR-AUC</b> specifically measures performance on the minority positive class (returns), while the <b>Brier Score</b> measures how well-calibrated the predicted probabilities (e.g., 78%) are against actual return frequencies.</li>
        <li><b>Q: How does SHAP work under the hood?</b><br/>
        <b>A:</b> SHAP (SHapley Additive exPlanations) comes from cooperative game theory. It calculates the marginal contribution of each feature across coalitions of features. Using <code>shap.TreeExplainer</code> on XGBoost, the sum of all features' SHAP values plus the base expected value equals the exact predicted log-odds of return for that specific transaction.</li>
    </ul>

    </body>
    </html>
    """

    mediabox = fitz.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)  # 0.5 inch margins

    story = fitz.Story(html=html_content)
    writer = fitz.DocumentWriter(out_path)
    more = True
    page_num = 1
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
        page_num += 1
    writer.close()

    # Add page numbers cleanly
    doc = fitz.open(out_path)
    total_pages = len(doc)
    for i, page in enumerate(doc, start=1):
        page.insert_text(
            fitz.Point(mediabox.width - 115, mediabox.height - 16),
            f"NoReturns Guide | Page {i} of {total_pages}",
            fontsize=8.2,
            color=(0.45, 0.48, 0.52),
        )
    doc.saveIncr()
    doc.close()
    print(f"Saved PDF guide to {out_path} ({total_pages} pages)")


if __name__ == "__main__":
    build_presentation_pdf()
