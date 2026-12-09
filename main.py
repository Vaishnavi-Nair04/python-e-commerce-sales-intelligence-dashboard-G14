"""
main.py  -  Runs the whole E-Commerce Sales Intelligence project end to end.
Usage:  python main.py
"""
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data"))

import pandas as pd
from data.generate_data import generate
from src import cleaning, analysis, visuals

DATA_DIR = os.path.join(BASE, "data")
OUT_DIR = os.path.join(BASE, "outputs")
pd.options.display.float_format = "{:,.2f}".format
pd.options.display.width = 120


def banner(title):
    print("\n" + "=" * 70 + f"\n  {title}\n" + "=" * 70)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    banner("STEP 1: DATA CREATION")
    if not all(os.path.exists(f"{DATA_DIR}/{f}.csv") for f in ("orders", "products", "customers")):
        generate(DATA_DIR)
    else:
        print("Dataset already present in data/ (delete CSVs to regenerate).")

    banner("STEP 2: CLEANING (re + Pandas) AND MERGING")
    df, report = cleaning.load_and_clean(DATA_DIR)
    raw_o, raw_p, raw_c = report["raw_rows"]
    print(f"Raw rows  -> orders: {raw_o}, products: {raw_p}, customers: {raw_c}")
    print(f"Duplicate orders removed      : {report['duplicate_orders_removed']}")
    print(f"Invalid order IDs removed     : {report['invalid_order_ids']}  e.g. {report['invalid_order_id_samples']}")
    print(f"Invalid e-mails blanked       : {report['invalid_emails']}")
    print(f"Duplicate customers removed   : {report['duplicate_customers_removed']}")
    print(f"Prices cleaned (symbols/commas): {report['price_cleaned']}")
    print(f"Missing quantities filled     : {report['missing_qty_filled']}")
    print(f"Cancelled/Returned (excluded) : {report['excluded_cancelled_returned']}")
    print(f"Final merged rows             : {report['final_rows']}")
    df.to_csv(f"{OUT_DIR}/cleaned_merged_orders.csv", index=False)

    banner("STEP 3: KPIs (NumPy)")
    kpis = analysis.compute_kpis(df)
    print(f"Total Revenue        : Rs. {kpis['total_revenue']:,.2f}")
    print(f"Total Orders         : {kpis['total_orders']:,}")
    print(f"Average Order Value  : Rs. {kpis['avg_order_value']:,.2f}")
    print(f"Median Order Value   : Rs. {kpis['median_order_value']:,.2f}")
    print(f"Units Sold           : {kpis['units_sold']:,}")
    print(f"Unique Customers     : {kpis['unique_customers']:,}")
    print(f"Avg MoM Growth       : {kpis['avg_mom_growth_pct']:.2f}%")
    print(f"Best Month           : {kpis['best_month']} (Rs. {kpis['best_month_revenue']:,.0f})")
    print(f"Cancel/Return Rate   : {kpis['cancel_return_rate_pct']:.2f}%")

    banner("STEP 4: ANALYSIS (groupby / pivot_table)")
    monthly = analysis.monthly_revenue(df)
    growth = analysis.month_over_month_growth(monthly)
    top = analysis.top_products(df, 10)
    cat = analysis.category_share(df)
    reg = analysis.region_sales(df)
    pivot = analysis.region_month_pivot(df)
    seasonal = analysis.seasonal_index(df)

    print("\nTop 10 products:\n", top.to_string(index=False))
    print("\nCategory share:\n", cat.to_string(index=False))
    print("\nRegion comparison:\n", reg.to_string(index=False))
    print("\nMonth-over-month growth (%):\n", growth.round(2).to_string())
    print("\nSeasonal index:\n", seasonal.to_string(index=False))
    peaks = seasonal.loc[seasonal["season"] == "Peak", "month"].tolist()
    print(f"\nPeak season months: {peaks}")

    top.to_csv(f"{OUT_DIR}/top_10_products.csv", index=False)
    cat.to_csv(f"{OUT_DIR}/category_share.csv", index=False)
    reg.to_csv(f"{OUT_DIR}/region_sales.csv", index=False)
    pivot.to_csv(f"{OUT_DIR}/region_month_pivot.csv")

    banner("STEP 5: VISUALIZATION (Matplotlib)")
    files = visuals.build_all(OUT_DIR, monthly, top, cat, reg, seasonal, pivot, kpis)
    for f in files:
        print(f"Saved outputs/{f}")
    print("\nDone. Project executed successfully.")


if __name__ == "__main__":
    main()
