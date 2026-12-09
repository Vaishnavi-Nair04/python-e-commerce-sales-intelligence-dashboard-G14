"""
cleaning.py  -  Data loading, regex validation/cleaning and merging (Pandas + re).
Also demonstrates list, tuple, dict and set usage.
"""
import re
from datetime import datetime
import numpy as np
import pandas as pd

# ---------- Regular-expression patterns (compiled once) ----------
ORDER_ID_RE = re.compile(r"^ORD-\d{4}-\d{5}$")                       # ORD-2025-00123
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")
PRICE_PREFIX_RE = re.compile(r"(?i)\b(rs|inr)\b\.?")                 # Rs. / INR text
PRICE_JUNK_RE = re.compile(r"[^\d.]")                                # symbols, commas, spaces

# date patterns -> strptime format  (tuple of tuples = immutable config)
DATE_PATTERNS = (
    (re.compile(r"^\d{4}-\d{2}-\d{2}$"), "%Y-%m-%d"),
    (re.compile(r"^\d{2}/\d{2}/\d{4}$"), "%d/%m/%Y"),
    (re.compile(r"^\d{2}-\d{2}-\d{4}$"), "%d-%m-%Y"),
    (re.compile(r"^[A-Za-z]{3} \d{2}, \d{4}$"), "%b %d, %Y"),
)


# ---------- Reusable functions ----------
def is_valid_order_id(order_id) -> bool:
    return bool(isinstance(order_id, str) and ORDER_ID_RE.match(order_id.strip()))


def is_valid_email(email) -> bool:
    return bool(isinstance(email, str) and EMAIL_RE.match(email.strip()))


def clean_price(text):
    """'₹1,299.00' / 'Rs. 1,299' / 'INR 1299' -> 1299.0"""
    if pd.isna(text):
        return np.nan
    s = PRICE_PREFIX_RE.sub("", str(text))
    s = PRICE_JUNK_RE.sub("", s)
    return float(s) if s else np.nan


def parse_date(text):
    """Detect the date format using regex, then parse it."""
    if pd.isna(text):
        return pd.NaT
    t = str(text).strip()
    for pattern, fmt in DATE_PATTERNS:
        if pattern.match(t):
            return datetime.strptime(t, fmt)
    return pd.NaT


# ---------- Table-level cleaning ----------
def clean_customers(df, report):
    before = len(df)
    df = df.drop_duplicates(subset="customer_id").copy()
    report["duplicate_customers_removed"] = before - len(df)
    df["email"] = df["email"].str.strip().str.lower()
    valid = df["email"].apply(is_valid_email)
    report["invalid_emails"] = int((~valid).sum())
    report["invalid_email_ids"] = set(df.loc[~valid, "customer_id"])      # set
    df.loc[~valid, "email"] = np.nan
    df["region"] = df["region"].str.strip().str.title()
    return df


def clean_products(df, report):
    df = df.drop_duplicates(subset="product_id").copy()
    df["unit_price"] = df["unit_price"].apply(clean_price)
    report["price_cleaned"] = int(df["unit_price"].notna().sum())
    return df


def clean_orders(df, report):
    n0 = len(df)
    df = df.drop_duplicates().copy()
    report["duplicate_orders_removed"] = n0 - len(df)

    valid = df["order_id"].apply(is_valid_order_id)
    report["invalid_order_ids"] = int((~valid).sum())
    report["invalid_order_id_samples"] = df.loc[~valid, "order_id"].head(5).tolist()  # list
    df = df[valid]

    df["order_date"] = df["order_date"].apply(parse_date)
    df = df.dropna(subset=["order_date", "customer_id"])
    report["missing_qty_filled"] = int(df["quantity"].isna().sum())
    df["quantity"] = df["quantity"].fillna(df["quantity"].median()).astype(int)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["month"] = df["order_date"].dt.to_period("M")
    return df


def load_and_clean(data_dir):
    report = {}                                                            # dict
    orders = pd.read_csv(f"{data_dir}/orders.csv")
    products = pd.read_csv(f"{data_dir}/products.csv")
    customers = pd.read_csv(f"{data_dir}/customers.csv")
    report["raw_rows"] = (len(orders), len(products), len(customers))      # tuple

    customers = clean_customers(customers, report)
    products = clean_products(products, report)
    orders = clean_orders(orders, report)

    # merge: orders + products + customers
    merged = (orders.merge(products, on="product_id", how="left")
                    .merge(customers, on="customer_id", how="left"))
    merged["revenue"] = merged["quantity"] * merged["unit_price"]
    merged = merged.dropna(subset=["revenue"])
    report["final_rows"] = len(merged)
    # revenue counts only successful orders
    merged["counted"] = ~merged["status"].isin(["Cancelled", "Returned"])
    report["excluded_cancelled_returned"] = int((~merged["counted"]).sum())
    return merged.reset_index(drop=True), report
