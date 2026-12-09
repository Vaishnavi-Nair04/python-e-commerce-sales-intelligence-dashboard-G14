"""
analysis.py  -  KPIs (NumPy) and groupby / pivot_table analysis (Pandas).
All functions work on the cleaned & merged DataFrame.
"""
import numpy as np
import pandas as pd

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def sales_data(df):
    """Only delivered / shipped orders count as sales."""
    return df[df["counted"]]


def monthly_revenue(df):
    s = sales_data(df).groupby("month")["revenue"].sum().sort_index()
    s.index = s.index.astype(str)
    return s


def month_over_month_growth(monthly):
    """MoM growth % using NumPy: (curr - prev) / prev * 100"""
    v = monthly.to_numpy(dtype=float)
    growth = np.full(len(v), np.nan)
    growth[1:] = np.diff(v) / v[:-1] * 100
    return pd.Series(growth, index=monthly.index, name="mom_growth_pct")


def compute_kpis(df):
    sd = sales_data(df)
    rev = sd["revenue"].to_numpy()
    order_totals = sd.groupby("order_id")["revenue"].sum().to_numpy()
    monthly = monthly_revenue(df)
    growth = month_over_month_growth(monthly)
    return {
        "total_revenue": float(np.sum(rev)),
        "total_orders": int(sd["order_id"].nunique()),
        "avg_order_value": float(np.mean(order_totals)),
        "median_order_value": float(np.median(order_totals)),
        "units_sold": int(sd["quantity"].sum()),
        "unique_customers": int(sd["customer_id"].nunique()),
        "avg_mom_growth_pct": float(np.nanmean(growth.to_numpy())),
        "best_month": monthly.idxmax(),
        "best_month_revenue": float(monthly.max()),
        "cancel_return_rate_pct": float((~df["counted"]).mean() * 100),
    }


def top_products(df, n=10):
    return (sales_data(df).groupby(["product_name", "category"])
            .agg(revenue=("revenue", "sum"), units=("quantity", "sum"))
            .sort_values("revenue", ascending=False).head(n).reset_index())


def category_share(df):
    cat = sales_data(df).groupby("category")["revenue"].sum().sort_values(ascending=False)
    share = (cat / cat.sum() * 100).round(2)
    return pd.DataFrame({"revenue": cat, "share_pct": share}).reset_index()


def region_sales(df):
    sd = sales_data(df)
    out = sd.groupby("region").agg(revenue=("revenue", "sum"),
                                   orders=("order_id", "nunique"),
                                   customers=("customer_id", "nunique")).reset_index()
    out["avg_order_value"] = (out["revenue"] / out["orders"]).round(2)
    return out.sort_values("revenue", ascending=False).reset_index(drop=True)


def region_month_pivot(df):
    sd = sales_data(df)
    return sd.pivot_table(index="region", columns=sd["order_date"].dt.month,
                          values="revenue", aggfunc="sum", fill_value=0)


def seasonal_index(df):
    """Seasonal index = month revenue / average monthly revenue (1.0 = average)."""
    m = monthly_revenue(df)
    idx = m.to_numpy() / np.mean(m.to_numpy())
    labels = [MONTH_NAMES[int(p.split("-")[1]) - 1] for p in m.index]
    res = pd.DataFrame({"month": labels, "revenue": m.to_numpy(), "seasonal_index": idx.round(2)})
    res["season"] = np.where(res["seasonal_index"] >= 1.15, "Peak",
                     np.where(res["seasonal_index"] <= 0.85, "Low", "Normal"))
    return res
