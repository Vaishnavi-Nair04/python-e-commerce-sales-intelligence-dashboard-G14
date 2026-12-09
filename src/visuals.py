"""
visuals.py  -  Matplotlib charts. Saves individual PNGs and a combined dashboard.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]


def _lakh(x, _pos=None):
    return f"{x / 1e5:g}L"


def revenue_trend(ax, monthly, growth=None):
    ax.plot(monthly.index, monthly.values, marker="o", color=COLORS[0], linewidth=2)
    ax.fill_between(range(len(monthly)), monthly.values, alpha=0.12, color=COLORS[0])
    ax.set_title("Monthly Revenue Trend (2025)", fontweight="bold")
    ax.set_ylabel("Revenue (Rs. lakh)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(_lakh))
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels([m[-2:] for m in monthly.index])
    ax.set_xlabel("Month")
    ax.grid(alpha=0.3)
    peak = monthly.idxmax()
    ax.annotate("Peak", (list(monthly.index).index(peak), monthly.max()),
                textcoords="offset points", xytext=(0, 10), ha="center", color=COLORS[3])


def top_products_bar(ax, top):
    t = top.iloc[::-1]
    ax.barh(t["product_name"], t["revenue"], color=COLORS[1])
    ax.set_title("Top 10 Products by Revenue", fontweight="bold")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_lakh))
    ax.set_xlabel("Revenue (Rs. lakh)")
    ax.grid(axis="x", alpha=0.3)


def category_pie(ax, cat):
    ax.pie(cat["revenue"], labels=cat["category"], autopct="%1.1f%%", startangle=90, pctdistance=0.78, labeldistance=1.08,
           colors=COLORS, wedgeprops={"edgecolor": "white"})
    ax.set_title("Category-wise Revenue Share", fontweight="bold")


def region_bar(ax, reg):
    ax.bar(reg["region"], reg["revenue"], color=COLORS[2])
    ax.set_title("Region-wise Revenue", fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(_lakh))
    ax.set_ylabel("Revenue (Rs. lakh)")
    ax.grid(axis="y", alpha=0.3)


def seasonal_bar(ax, seasonal):
    cmap = {"Peak": COLORS[3], "Normal": COLORS[0], "Low": COLORS[4]}
    ax.bar(seasonal["month"], seasonal["seasonal_index"], color=[cmap[s] for s in seasonal["season"]])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Seasonal Index (1.0 = average month)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)


def heatmap(ax, pivot):
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Region x Month Revenue Heatmap", fontweight="bold")
    return im


def _save_single(func, args, path, size=(8, 5)):
    fig, ax = plt.subplots(figsize=size)
    func(ax, *args)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_all(out_dir, monthly, top, cat, reg, seasonal, pivot, kpis):
    os.makedirs(out_dir, exist_ok=True)
    _save_single(revenue_trend, (monthly,), f"{out_dir}/revenue_trend.png")
    _save_single(top_products_bar, (top,), f"{out_dir}/top_products.png")
    _save_single(category_pie, (cat,), f"{out_dir}/category_share.png", (6, 6))
    _save_single(region_bar, (reg,), f"{out_dir}/region_sales.png")
    _save_single(seasonal_bar, (seasonal,), f"{out_dir}/seasonal_index.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    im = heatmap(ax, pivot)
    fig.colorbar(im, ax=ax, label="Revenue")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/region_month_heatmap.png", dpi=150)
    plt.close(fig)

    # ---- combined dashboard ----
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("E-Commerce Sales Intelligence Dashboard", fontsize=20, fontweight="bold", y=1.0)
    kpi_text = (f"Total Revenue: Rs. {kpis['total_revenue']/1e5:,.1f} L     "
                f"Orders: {kpis['total_orders']:,}     "
                f"Avg Order Value: Rs. {kpis['avg_order_value']:,.0f}     "
                f"Avg MoM Growth: {kpis['avg_mom_growth_pct']:.1f}%     "
                f"Best Month: {kpis['best_month']}")
    fig.text(0.5, 0.925, kpi_text, ha="center", fontsize=12,
             bbox=dict(boxstyle="round", facecolor="#EEF3F9", edgecolor="#4C78A8"))
    gs = fig.add_gridspec(2, 3, top=0.88, hspace=0.35, wspace=0.3)
    revenue_trend(fig.add_subplot(gs[0, :2]), monthly)
    category_pie(fig.add_subplot(gs[0, 2]), cat)
    top_products_bar(fig.add_subplot(gs[1, :2]), top)
    region_bar(fig.add_subplot(gs[1, 2]), reg)
    fig.savefig(f"{out_dir}/dashboard.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ["dashboard.png", "revenue_trend.png", "top_products.png", "category_share.png",
            "region_sales.png", "seasonal_index.png", "region_month_heatmap.png"]
