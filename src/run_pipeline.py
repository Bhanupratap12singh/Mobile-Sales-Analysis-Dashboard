"""End-to-end orchestration runner for Mobile Sales Data Analytics & Forecasting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_cleaning import run_cleaning
from src.eda_analysis import run_eda
from src.predictive_modeling import run_predictive_modeling


def main(input_excel: str = "Mobile Sales Data.xlsx") -> None:
    """Execute data cleaning, EDA + chart export, and predictive modeling sequentially."""
    print("[1/3] Cleaning and auditing raw dataset...")
    cleaned_df, quality_report = run_cleaning(input_excel=input_excel)
    print(
        f"      Cleaned {len(cleaned_df)} rows "
        f"({quality_report['date_range']['start']} to {quality_report['date_range']['end']}); "
        f"standardized {quality_report['abbreviated_day_names_standardized']} day names."
    )

    print("[2/3] Running Exploratory Data Analysis and generating charts...")
    eda_summary, charts = run_eda()
    kpis = eda_summary["kpis"]
    print(
        f"      Total Revenue: ₹{kpis['total_revenue_inr']:,.2f} | "
        f"Units: {kpis['total_units_sold']:,} | "
        f"Transactions: {kpis['total_transactions']:,} | "
        f"Charts: {len(charts)}"
    )

    print("[3/3] Training predictive models and generating 6-month revenue forecast...")
    model_results = run_predictive_modeling()
    best_name = model_results["transaction_revenue_prediction"]["best_model"]
    best_metrics = model_results["transaction_revenue_prediction"]["models"][best_name]
    ts_mape = model_results["monthly_revenue_forecasting"]["backtest_mape_pct"]
    print(
        f"      Best Revenue Model: {best_name} (R²={best_metrics['r2']}, MAE=₹{best_metrics['mae_inr']:,.2f}) | "
        f"Monthly Forecast Backtest MAPE: {ts_mape}%"
    )
    print("Pipeline complete. Reports saved under outputs/reports/ and charts under outputs/charts/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Mobile Sales Analytics & Forecasting pipeline.")
    parser.add_argument(
        "--input",
        default="Mobile Sales Data.xlsx",
        help="Path to the raw Excel dataset (default: 'Mobile Sales Data.xlsx').",
    )
    args = parser.parse_args()
    if not Path(args.input).exists():
        raise SystemExit(f"Input file not found: {args.input}")
    main(input_excel=args.input)
