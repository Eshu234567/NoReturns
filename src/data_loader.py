"""
Phase 1: Data Acquisition (TheLook eCommerce Schema Generator)
Generates interconnected synthetic e-commerce tables matching Google BigQuery's
`bigquery-public-data.thelook_ecommerce` dataset schema (`users`, `products`,
`orders`, `order_items`) and exports both raw relational tables and the
consolidated raw query extract.
"""
import os
import numpy as np
import pandas as pd


CATEGORIES = [
    ("Jeans", "Men", 0.24, 45, 140),
    ("Outerwear & Coats", "Women", 0.27, 65, 220),
    ("Dresses", "Women", 0.31, 40, 180),
    ("Swim", "Women", 0.28, 30, 95),
    ("Suits & Sport Coats", "Men", 0.26, 90, 280),
    ("Sweaters", "Women", 0.19, 35, 110),
    ("Active", "Men", 0.14, 25, 85),
    ("Tops & Tees", "Women", 0.15, 18, 60),
    ("Fashion Hoodies & Sweatshirts", "Men", 0.16, 30, 90),
    ("Shorts", "Men", 0.13, 22, 65),
    ("Accessories", "Women", 0.08, 12, 55),
    ("Plus", "Women", 0.25, 35, 120),
    ("Socks & Hosiery", "Underwear", 0.05, 8, 25),
    ("Sleep & Lounge", "Women", 0.12, 25, 75),
    ("Intimates", "Women", 0.18, 20, 70),
]

BRANDS = [
    ("Calvin Klein", 0.04),
    ("Levi's", -0.02),
    ("Allegra K", 0.08),
    ("Carhartt", -0.05),
    ("7 For All Mankind", 0.06),
    ("Tommy Hilfiger", 0.01),
    ("Volcom", -0.01),
    ("Columbia", -0.04),
    ("Diesel", 0.05),
    ("Nike", -0.03),
    ("Ray-Ban", -0.04),
    ("Guess", 0.07),
    ("Hanes", -0.06),
    ("Speedo", 0.03),
    ("Michael Kors", 0.05),
]

COUNTRIES = ["United States", "United Kingdom", "China", "Brazil", "Spain", "France", "Germany", "Australia"]
COUNTRY_WEIGHTS = [0.45, 0.12, 0.12, 0.08, 0.07, 0.06, 0.05, 0.05]

TRAFFIC_SOURCES = ["Search", "Organic", "Email", "Facebook", "Display"]
TRAFFIC_WEIGHTS = [0.50, 0.20, 0.12, 0.10, 0.08]
TRAFFIC_RISK = {"Search": 0.0, "Organic": -0.03, "Email": -0.04, "Facebook": 0.05, "Display": 0.06}


def generate_thelook_data(raw_dir: str = "data/raw", n_users: int = 850, n_products: int = 400, n_orders: int = 6800, seed: int = 42):
    os.makedirs(raw_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Users table
    user_ids = np.arange(1, n_users + 1)
    ages = rng.integers(18, 70, size=n_users)
    genders = rng.choice(["F", "M"], size=n_users, p=[0.54, 0.46])
    countries = rng.choice(COUNTRIES, size=n_users, p=COUNTRY_WEIGHTS)
    traffic_sources = rng.choice(TRAFFIC_SOURCES, size=n_users, p=TRAFFIC_WEIGHTS)
    # Latent customer return propensity creating realistic behavioral profiles
    user_propensity = rng.choice(
        [0.03, 0.14, 0.52, 0.80],
        size=n_users,
        p=[0.44, 0.28, 0.16, 0.12]
    ) + rng.normal(0, 0.025, size=n_users)
    user_propensity = np.clip(user_propensity, 0.01, 0.90)

    base_date = pd.Timestamp("2024-01-01")
    created_offsets = rng.integers(0, 365, size=n_users)
    account_created_at = [base_date + pd.Timedelta(days=int(d)) for d in created_offsets]

    users_df = pd.DataFrame({
        "id": user_ids,
        "first_name": [f"UserFirst_{i}" for i in user_ids],
        "last_name": [f"UserLast_{i}" for i in user_ids],
        "email": [f"user_{i}@example.com" for i in user_ids],
        "age": ages,
        "gender": genders,
        "country": countries,
        "traffic_source": traffic_sources,
        "created_at": account_created_at,
        "_latent_propensity": user_propensity,
    })

    # 2. Products table
    product_ids = np.arange(1, n_products + 1)
    cat_indices = rng.integers(0, len(CATEGORIES), size=n_products)
    brand_indices = rng.integers(0, len(BRANDS), size=n_products)

    prod_cats, prod_depts, prod_cat_risk, prod_retail, prod_cost, prod_brands, prod_brand_risk = [], [], [], [], [], [], []
    for c_idx, b_idx in zip(cat_indices, brand_indices):
        cat_name, dept_name, c_risk, p_min, p_max = CATEGORIES[c_idx]
        b_name, b_risk = BRANDS[b_idx]
        retail = round(float(rng.uniform(p_min, p_max)), 2)
        cost = round(retail * float(rng.uniform(0.38, 0.62)), 2)
        prod_cats.append(cat_name)
        prod_depts.append(dept_name)
        prod_cat_risk.append(c_risk)
        prod_retail.append(retail)
        prod_cost.append(cost)
        prod_brands.append(b_name)
        prod_brand_risk.append(b_risk)

    products_df = pd.DataFrame({
        "id": product_ids,
        "category": prod_cats,
        "department": prod_depts,
        "brand": prod_brands,
        "retail_price": prod_retail,
        "cost": prod_cost,
        "sku": [f"SKU-{10000 + i}" for i in product_ids],
        "_cat_risk": prod_cat_risk,
        "_brand_risk": prod_brand_risk,
    })

    # 3. Orders & Order Items tables
    # Active shoppers buy more often
    user_weights = rng.gamma(shape=1.8, scale=1.0, size=n_users)
    user_weights = user_weights / user_weights.sum()
    order_user_ids = rng.choice(user_ids, size=n_orders, p=user_weights)

    user_lookup = users_df.set_index("id").to_dict(orient="index")
    prod_lookup = products_df.set_index("id").to_dict(orient="index")

    orders_rows = []
    items_rows = []
    item_id_counter = 1

    for order_id in range(1, n_orders + 1):
        u_id = int(order_user_ids[order_id - 1])
        u_info = user_lookup[u_id]
        # Order occurs after account creation
        days_after = int(rng.integers(1, 420))
        order_date = u_info["created_at"] + pd.Timedelta(
            days=days_after,
            hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 60)),
        )
        num_items = int(rng.choice([1, 2, 3, 4], p=[0.52, 0.28, 0.13, 0.07]))
        # Order status distribution (Complete/Returned mature vs Cancelled/Processing)
        base_status = rng.choice(
            ["Complete", "Cancelled", "Processing", "Shipped"],
            p=[0.88, 0.04, 0.04, 0.04]
        )

        chosen_prods = rng.choice(product_ids, size=num_items, replace=False)
        any_returned = False

        for p_id in chosen_prods:
            p_info = prod_lookup[int(p_id)]
            # Sale price: usually retail price or slightly discounted/marked
            discount_factor = float(rng.choice([1.0, 0.95, 0.90, 0.85, 1.05], p=[0.55, 0.15, 0.15, 0.10, 0.05]))
            sale_price = round(p_info["retail_price"] * discount_factor, 2)

            # Calculate true return probability using pre-purchase drivers
            # Drivers: user propensity, category risk, price effect, order basket size, brand risk, age, traffic source
            price_norm = min(max((sale_price - 50.0) / 110.0, -0.35), 1.15)
            basket_bump = 0.28 * (num_items - 1)  # bracketing / multi-item orders return more
            age_effect = 0.22 if u_info["age"] < 28 else (-0.18 if u_info["age"] > 50 else 0.0)
            weekend_bump = 0.14 if order_date.dayofweek >= 5 else 0.0
            traffic_bump = 2.5 * TRAFFIC_RISK[u_info["traffic_source"]]
            # Nonlinear interaction: high price item in high-return category or large basket
            interaction_bump = 0.55 if (p_info["_cat_risk"] >= 0.24 and sale_price > 85) else 0.0
            serial_bracketing = 0.65 if (u_info["_latent_propensity"] > 0.45 and num_items >= 2) else 0.0

            logit = (
                -3.55
                + 4.4 * u_info["_latent_propensity"]
                + 4.2 * p_info["_cat_risk"]
                + 1.35 * price_norm
                + basket_bump
                + 2.8 * p_info["_brand_risk"]
                + age_effect
                + weekend_bump
                + traffic_bump
                + interaction_bump
                + serial_bracketing
                + float(rng.normal(0, 0.22))
            )
            prob_return = 1.0 / (1.0 + np.exp(-logit))

            if base_status == "Complete":
                is_ret = bool(rng.random() < prob_return)
                if is_ret:
                    any_returned = True
                    item_status = "Returned"
                    returned_at = order_date + pd.Timedelta(days=int(rng.integers(3, 21)))
                else:
                    item_status = "Complete"
                    returned_at = pd.NaT
            else:
                item_status = base_status
                returned_at = pd.NaT

            items_rows.append({
                "id": item_id_counter,
                "order_id": order_id,
                "user_id": u_id,
                "product_id": int(p_id),
                "status": item_status,
                "created_at": order_date,
                "returned_at": returned_at,
                "sale_price": sale_price,
            })
            item_id_counter += 1

        orders_rows.append({
            "order_id": order_id,
            "user_id": u_id,
            "status": "Returned" if any_returned else base_status,
            "created_at": order_date,
            "num_of_item": num_items,
        })

    orders_df = pd.DataFrame(orders_rows)
    order_items_df = pd.DataFrame(items_rows)

    # Save raw tables (without internal latent generation cols)
    users_export = users_df.drop(columns=["_latent_propensity"])
    products_export = products_df.drop(columns=["_cat_risk", "_brand_risk"])

    users_export.to_csv(os.path.join(raw_dir, "users.csv"), index=False)
    products_export.to_csv(os.path.join(raw_dir, "products.csv"), index=False)
    orders_df.to_csv(os.path.join(raw_dir, "orders.csv"), index=False)
    order_items_df.to_csv(os.path.join(raw_dir, "order_items.csv"), index=False)

    # Also build the Phase 1 BigQuery SQL consolidated extract (one row per purchased item)
    consolidated = (
        order_items_df.rename(columns={"id": "item_id", "created_at": "purchase_date", "status": "item_status"})
        .merge(products_df.drop(columns=["_cat_risk", "_brand_risk"]), left_on="product_id", right_on="id", suffixes=("", "_prod"))
        .drop(columns=["id"])
        .merge(users_df.drop(columns=["_latent_propensity"]).rename(columns={"created_at": "account_created_at"}), left_on="user_id", right_on="id")
        .drop(columns=["id"])
        .merge(orders_df[["order_id", "num_of_item", "status"]].rename(columns={"status": "order_status"}), on="order_id")
    )
    consolidated["returned"] = consolidated["returned_at"].notna().astype(int)
    consolidated.to_csv(os.path.join(raw_dir, "thelook_consolidated_raw.csv"), index=False)
    return consolidated


if __name__ == "__main__":
    df = generate_thelook_data()
    print(f"Generated TheLook dataset with {len(df)} order items. Overall raw return rate: {df['returned'].mean():.2%}")
