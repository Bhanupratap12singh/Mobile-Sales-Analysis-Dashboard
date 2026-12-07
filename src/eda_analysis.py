"""Exploratory Data Analysis (EDA), KPI aggregation, and chart generation for Mobile Sales."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _configure_plot_style() -> None:
    """Apply consistent clean styling for all generated charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute business KPIs and multi-dimensional aggregations matching the BI dashboard."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    total_revenue = float(df["Total Revenue"].sum())
    total_units = int(df["Units Sold"].sum())
    total_tx = int(len(df))

    kpis = {
        "total_transactions": total_tx,
        "total_units_sold": total_units,
        "total_revenue_inr": round(total_revenue, 2),
        "average_order_value_inr": round(total_revenue / total_tx, 2),
        "average_unit_price_inr": round(float(df["Price Per Unit"].mean()), 2),
        "median_unit_price_inr": round(float(df["Price Per Unit"].median()), 2),
        "average_units_per_transaction": round(float(df["Units Sold"].mean()), 2),
        "average_customer_rating": round(float(df["Customer Ratings"].mean()), 2),
        "satisfaction_rate_4plus_pct": round(float((df["Customer Ratings"] >= 4).mean() * 100), 2),
        "average_customer_age": round(float(df["Customer Age"].mean()), 2),
    }

    brand_summary = (
        df.groupby("Brand", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
            avg_unit_price=("Price Per Unit", "mean"),
            avg_rating=("Customer Ratings", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    brand_summary["revenue_share_pct"] = (
        brand_summary["total_revenue"] / total_revenue * 100
    ).round(2)
    brand_summary["total_revenue"] = brand_summary["total_revenue"].round(2)
    brand_summary["avg_unit_price"] = brand_summary["avg_unit_price"].round(2)
    brand_summary["avg_rating"] = brand_summary["avg_rating"].round(2)

    model_summary = (
        df.groupby(["Brand", "Mobile Model"], as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
            avg_unit_price=("Price Per Unit", "mean"),
            avg_rating=("Customer Ratings", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    model_summary["total_revenue"] = model_summary["total_revenue"].round(2)
    model_summary["avg_unit_price"] = model_summary["avg_unit_price"].round(2)
    model_summary["avg_rating"] = model_summary["avg_rating"].round(2)

    city_summary = (
        df.groupby("City", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    city_summary["revenue_share_pct"] = (
        city_summary["total_revenue"] / total_revenue * 100
    ).round(2)
    city_summary["total_revenue"] = city_summary["total_revenue"].round(2)

    payment_summary = (
        df.groupby("Payment Method", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
        )
        .sort_values("transactions", ascending=False)
    )
    payment_summary["transaction_share_pct"] = (
        payment_summary["transactions"] / total_tx * 100
    ).round(2)
    payment_summary["total_revenue"] = payment_summary["total_revenue"].round(2)

    segment_summary = (
        df.groupby("Price_Segment", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    segment_summary["total_revenue"] = segment_summary["total_revenue"].round(2)

    yearly_summary = (
        df.groupby("Year", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
        )
        .sort_values("Year")
    )
    yearly_summary["total_revenue"] = yearly_summary["total_revenue"].round(2)

    monthly_summary = (
        df.groupby("Year_Month", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
            avg_price=("Price Per Unit", "mean"),
        )
        .sort_values("Year_Month")
    )
    monthly_summary["total_revenue"] = monthly_summary["total_revenue"].round(2)
    monthly_summary["avg_price"] = monthly_summary["avg_price"].round(2)

    day_summary = (
        df.groupby("Day Name", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
        )
    )
    day_summary["Day Name"] = pd.Categorical(day_summary["Day Name"], categories=DAY_ORDER, ordered=True)
    day_summary = day_summary.sort_values("Day Name")
    day_summary["total_revenue"] = day_summary["total_revenue"].round(2)

    rating_summary = (
        df.groupby("Customer Ratings", as_index=False)
        .agg(transactions=("Transaction ID", "count"), total_revenue=("Total Revenue", "sum"))
        .sort_values("Customer Ratings", ascending=False)
    )
    rating_summary["total_revenue"] = rating_summary["total_revenue"].round(2)

    corr_cols = [
        "Units Sold",
        "Price Per Unit",
        "Total Revenue",
        "Customer Age",
        "Customer Ratings",
        "Month",
        "Year",
        "Day_of_Week_Num",
    ]
    corr_matrix = df[corr_cols].corr().round(4).to_dict()

    return {
        "kpis": kpis,
        "by_brand": brand_summary.to_dict(orient="records"),
        "by_model": model_summary.to_dict(orient="records"),
        "by_city": city_summary.to_dict(orient="records"),
        "by_payment_method": payment_summary.to_dict(orient="records"),
        "by_price_segment": segment_summary.to_dict(orient="records"),
        "by_year": yearly_summary.to_dict(orient="records"),
        "by_month": monthly_summary.to_dict(orient="records"),
        "by_day_of_week": day_summary.to_dict(orient="records"),
        "by_rating": rating_summary.to_dict(orient="records"),
        "correlation_matrix": corr_matrix,
    }


def generate_eda_charts(df: pd.DataFrame, charts_dir: str | Path = "outputs/charts") -> list[Path]:
    """Create and save publication-quality EDA visualizations."""
    _configure_plot_style()
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Monthly Revenue & Units Trend
    monthly = (
        df.groupby("Year_Month", as_index=False)
        .agg(total_revenue=("Total Revenue", "sum"), units_sold=("Units Sold", "sum"))
        .sort_values("Year_Month")
    )
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(monthly["Year_Month"], monthly["total_revenue"] / 1e6, marker="o", color="#1f77b4", linewidth=2)
    ax1.fill_between(monthly["Year_Month"], monthly["total_revenue"] / 1e6, alpha=0.15, color="#1f77b4")
    ax1.set_title("Monthly Mobile Sales Revenue Trend (INR Millions)")
    ax1.set_ylabel("Revenue (₹ Millions)")

    ax2.bar(monthly["Year_Month"], monthly["units_sold"], color="#2ca02c", alpha=0.8)
    ax2.set_title("Monthly Units Sold")
    ax2.set_ylabel("Units Sold")
    ax2.set_xlabel("Month (YYYY-MM)")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    p1 = out_dir / "01_monthly_sales_trend.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Brand Revenue & Top Mobile Models
    brand_df = df.groupby("Brand", as_index=False)["Total Revenue"].sum().sort_values("Total Revenue", ascending=True)
    model_df = (
        df.groupby("Mobile Model", as_index=False)["Total Revenue"]
        .sum()
        .sort_values("Total Revenue", ascending=True)
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.barh(brand_df["Brand"], brand_df["Total Revenue"] / 1e7, color=sns.color_palette("viridis", len(brand_df)))
    ax1.set_title("Total Revenue by Brand (INR Crores)")
    ax1.set_xlabel("Revenue (₹ Crores)")

    ax2.barh(model_df["Mobile Model"], model_df["Total Revenue"] / 1e7, color=sns.color_palette("mako", len(model_df)))
    ax2.set_title("Total Revenue by Mobile Model (INR Crores)")
    ax2.set_xlabel("Revenue (₹ Crores)")
    plt.tight_layout()
    p2 = out_dir / "02_brand_and_model_performance.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Top 10 Cities & Payment Method Mix
    city_df = (
        df.groupby("City", as_index=False)["Total Revenue"]
        .sum()
        .sort_values("Total Revenue", ascending=False)
        .head(10)
        .sort_values("Total Revenue", ascending=True)
    )
    pay_df = df["Payment Method"].value_counts()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1.barh(city_df["City"], city_df["Total Revenue"] / 1e7, color="#ff7f0e")
    ax1.set_title("Top 10 Cities by Total Revenue")
    ax1.set_xlabel("Revenue (₹ Crores)")

    wedges, texts, autotexts = ax2.pie(
        pay_df.values,
        labels=pay_df.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=sns.color_palette("pastel"),
    )
    ax2.set_title("Transactions by Payment Method")
    plt.tight_layout()
    p3 = out_dir / "03_top_cities_and_payments.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Price Segments & Customer Ratings
    seg_df = df.groupby("Price_Segment", as_index=False)["Total Revenue"].sum()
    rating_df = df["Customer Ratings"].value_counts().sort_index()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=seg_df, x="Price_Segment", y="Total Revenue", hue="Price_Segment", legend=False, ax=ax1, palette="Set2")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"₹{x/1e7:.1f}Cr"))
    ax1.set_title("Revenue by Price Segment")
    ax1.set_xlabel("Price Segment")
    ax1.set_ylabel("Total Revenue")

    sns.barplot(x=rating_df.index.astype(str), y=rating_df.values, hue=rating_df.index.astype(str), legend=False, ax=ax2, palette="YlGnBu")
    ax2.set_title("Customer Ratings Distribution (1–5)")
    ax2.set_xlabel("Star Rating")
    ax2.set_ylabel("Number of Transactions")
    plt.tight_layout()
    p4 = out_dir / "04_price_segment_and_ratings.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Correlation Heatmap
    corr_cols = ["Units Sold", "Price Per Unit", "Total Revenue", "Customer Age", "Customer Ratings", "Month", "Year"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    p5 = out_dir / "05_correlation_heatmap.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def run_eda(
    cleaned_csv: str | Path = "data/cleaned_mobile_sales.csv",
    summary_json: str | Path = "outputs/reports/eda_summary.json",
    charts_dir: str | Path = "outputs/charts",
) -> tuple[dict[str, Any], list[Path]]:
    """Run full EDA summary and chart generation."""
    df = pd.read_csv(cleaned_csv)
    summary = compute_eda_summary(df)
    charts = generate_eda_charts(df, charts_dir=charts_dir)

    out_path = Path(summary_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary, charts


if __name__ == "__main__":
    summary_data, chart_files = run_eda()
    print("KPIs:", json.dumps(summary_data["kpis"], indent=2))
    print(f"Generated {len(chart_files)} charts in outputs/charts/")
