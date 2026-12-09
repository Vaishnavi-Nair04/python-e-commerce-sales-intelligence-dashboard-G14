"""
generate_data.py
Creates realistic, intentionally MESSY synthetic e-commerce data:
  data/customers.csv, data/products.csv, data/orders.csv
Messy values: mixed date formats, currency symbols/commas in prices,
invalid order IDs and e-mails, missing values and duplicate rows.
"""
import os
import random
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

REGIONS = ["North", "South", "East", "West", "Central"]
CITIES = {
    "North": ["Delhi", "Chandigarh", "Jaipur"],
    "South": ["Bengaluru", "Chennai", "Hyderabad"],
    "East": ["Kolkata", "Bhubaneswar", "Patna"],
    "West": ["Mumbai", "Pune", "Ahmedabad"],
    "Central": ["Nagpur", "Bhopal", "Indore"],
}
CATALOG = {
    "Electronics": ["Wireless Earbuds", "Smart Watch", "Bluetooth Speaker", "Power Bank",
                    "Gaming Mouse", "Webcam", "USB Hub", "LED Monitor", "Keyboard", "Tablet"],
    "Fashion": ["Denim Jacket", "Running Shoes", "Cotton T-Shirt", "Handbag", "Sunglasses",
                "Formal Shirt", "Sneakers", "Kurta Set", "Backpack", "Wrist Watch"],
    "Home & Kitchen": ["Air Fryer", "Mixer Grinder", "Cookware Set", "Bedsheet Set", "Table Lamp",
                       "Water Bottle", "Vacuum Cleaner", "Wall Clock", "Dinner Set", "Iron Box"],
    "Books": ["Python Basics", "Data Science Guide", "Fiction Bestseller", "Self Help Book",
              "History of India", "Cookbook", "Kids Story Set", "Finance 101", "Biography", "Comics Pack"],
    "Beauty": ["Face Wash", "Moisturizer", "Perfume", "Lipstick Set", "Hair Dryer",
               "Sunscreen", "Shampoo Pack", "Trimmer", "Face Serum", "Makeup Kit"],
    "Sports": ["Yoga Mat", "Dumbbell Set", "Cricket Bat", "Football", "Skipping Rope",
               "Badminton Racket", "Fitness Band", "Cycling Gloves", "Gym Bag", "Resistance Bands"],
}
PRICE_RANGE = {"Electronics": (1500, 24000), "Fashion": (400, 4500), "Home & Kitchen": (350, 9000),
               "Books": (150, 900), "Beauty": (200, 3500), "Sports": (250, 6000)}
FIRST = ["Aarav", "Vivaan", "Aditya", "Ananya", "Diya", "Ishaan", "Kavya", "Meera", "Rohan", "Saanvi",
         "Arjun", "Neha", "Priya", "Rahul", "Sneha", "Karan", "Pooja", "Varun", "Isha", "Nikhil"]
LAST = ["Sharma", "Nair", "Patil", "Reddy", "Singh", "Das", "Iyer", "Gupta", "Khan", "Joshi"]


def price_text(p):
    """Return price as messy text (symbols / commas / prefixes)."""
    style = random.choice([0, 1, 2, 3, 4])
    if style == 0:
        return f"₹{p:,.2f}"
    if style == 1:
        return f"Rs. {p:,.0f}"
    if style == 2:
        return f"INR {p:,.2f}"
    if style == 3:
        return f"{p:,.2f}"
    return f"₹ {p:,.0f}"


def date_text(d):
    """Return date in one of several formats."""
    style = random.choice([0, 1, 2, 3])
    if style == 0:
        return d.strftime("%Y-%m-%d")
    if style == 1:
        return d.strftime("%d/%m/%Y")
    if style == 2:
        return d.strftime("%b %d, %Y")
    return d.strftime("%d-%m-%Y")


def make_customers(n=300):
    rows = []
    for i in range(1, n + 1):
        name = f"{random.choice(FIRST)} {random.choice(LAST)}"
        region = random.choices(REGIONS, weights=[22, 26, 14, 28, 10])[0]
        email = f"{name.lower().replace(' ', '.')}{i}@{random.choice(['gmail.com', 'yahoo.com', 'outlook.com', 'mail.in'])}"
        r = random.random()
        if r < 0.06:
            email = email.replace("@", "@@")        # invalid
        elif r < 0.10:
            email = email.split("@")[0] + "gmail.com"  # missing @
        elif r < 0.13:
            email = email.upper()                    # valid but upper case
        elif r < 0.15:
            email = None                             # missing
        rows.append({"customer_id": f"C{i:04d}", "customer_name": name, "email": email,
                     "region": region, "city": random.choice(CITIES[region])})
    df = pd.DataFrame(rows)
    df = pd.concat([df, df.sample(5, random_state=1)], ignore_index=True)  # duplicates
    return df


def make_products():
    rows, pid = [], 1
    for cat, names in CATALOG.items():
        lo, hi = PRICE_RANGE[cat]
        for nm in names:
            price = round(random.uniform(lo, hi), -1) + random.choice([0, 9, 99])
            rows.append({"product_id": f"P{pid:03d}", "product_name": nm, "category": cat,
                         "unit_price": price_text(price)})
            pid += 1
    return pd.DataFrame(rows)


def make_orders(customers, products, n=3500):
    cust_ids = customers["customer_id"].unique()
    prod_ids = products["product_id"].tolist()
    # seasonality: festive months (Oct-Dec) are strongest
    month_w = np.array([0.8, 0.7, 0.8, 0.8, 0.9, 0.9, 1.0, 1.0, 1.1, 1.5, 1.8, 1.7])
    month_w = month_w / month_w.sum()
    # popular products
    pop_w = np.random.dirichlet(np.ones(len(prod_ids)) * 0.6)
    rows = []
    for i in range(1, n + 1):
        month = np.random.choice(range(1, 13), p=month_w)
        day = random.randint(1, 28)
        d = pd.Timestamp(2025, month, day)
        oid = f"ORD-2025-{i:05d}"
        r = random.random()
        if r < 0.03:
            oid = f"ORD2025{i:05d}"          # invalid format
        elif r < 0.05:
            oid = f"ord-2025-{i:05d}"        # wrong case
        elif r < 0.06:
            oid = f"ORD-25-{i:03d}"          # wrong digits
        cid = random.choice(cust_ids)
        if random.random() < 0.015:
            cid = None                        # missing customer
        qty = int(np.random.choice([1, 2, 3, 4, 5], p=[.5, .25, .14, .07, .04]))
        qty_val = None if random.random() < 0.02 else qty
        status = random.choices(["Delivered", "Shipped", "Cancelled", "Returned"], weights=[78, 10, 8, 4])[0]
        rows.append({"order_id": oid, "customer_id": cid,
                     "product_id": np.random.choice(prod_ids, p=pop_w),
                     "order_date": date_text(d), "quantity": qty_val, "status": status})
    df = pd.DataFrame(rows)
    df = pd.concat([df, df.sample(60, random_state=2)], ignore_index=True)  # duplicates
    return df.sample(frac=1, random_state=3).reset_index(drop=True)


def generate(data_dir=DATA_DIR):
    customers = make_customers()
    products = make_products()
    orders = make_orders(customers, products)
    customers.to_csv(os.path.join(data_dir, "customers.csv"), index=False)
    products.to_csv(os.path.join(data_dir, "products.csv"), index=False, encoding="utf-8")
    orders.to_csv(os.path.join(data_dir, "orders.csv"), index=False)
    print(f"[generate_data] customers={len(customers)} products={len(products)} orders={len(orders)} -> data/")


if __name__ == "__main__":
    generate()
