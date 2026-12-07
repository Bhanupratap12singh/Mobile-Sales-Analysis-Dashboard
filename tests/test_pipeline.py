"""Automated test suite for the Mobile Sales Data cleaning, EDA, and modeling pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data_cleaning import DAY_NAME_MAP, clean_sales_data, load_raw_data
from src.eda_analysis import compute_eda_summary
from src.predictive_modeling import forecast_monthly_revenue, train_transaction_revenue_models

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_EXCEL = ROOT_DIR / "Mobile Sales Data.xlsx"


def test_raw_data_loads_expected_shape() -> None:
    df = load_raw_data(RAW_EXCEL)
    assert len(df) == 3835
    assert "Transaction ID" in df.columns
    assert "Mobile Model" in df.columns


def test_data_cleaning_standardizes_day_names_and_features() -> None:
    raw_df = load_raw_data(RAW_EXCEL)
    cleaned_df, report = clean_sales_data(raw_df)

    assert report["cleaned_rows"] == 3835
    assert report["cleaned_missing_cells"] == 0
    assert report["abbreviated_day_names_standardized"] == 23
    assert not cleaned_df["Day Name"].isin(DAY_NAME_MAP.keys()).any()
    assert cleaned_df["Day Name"].nunique() == 7
    assert (cleaned_df["Total Revenue"] >= 0).all()
    assert set(cleaned_df["Price_Segment"].unique()) == {
        "Budget (<= ₹25K)",
        "Mid-Range (₹25K–₹50K)",
        "Premium (> ₹50K)",
    }


def test_eda_summary_kpis_consistency() -> None:
    raw_df = load_raw_data(RAW_EXCEL)
    cleaned_df, _ = clean_sales_data(raw_df)
    summary = compute_eda_summary(cleaned_df)

    kpis = summary["kpis"]
    assert kpis["total_transactions"] == 3835
    assert kpis["total_units_sold"] == 19150
    assert abs(kpis["total_revenue_inr"] - 769204987.97) < 1.0
    assert len(summary["by_brand"]) == 5
    assert len(summary["by_model"]) == 15
    assert len(summary["by_city"]) == 19
    assert len(summary["by_payment_method"]) == 4


def test_predictive_models_and_forecast_outputs(tmp_path: Path) -> None:
    raw_df = load_raw_data(RAW_EXCEL)
    cleaned_df, _ = clean_sales_data(raw_df)

    charts_dir = tmp_path / "charts"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    tx_res = train_transaction_revenue_models(
        cleaned_df, charts_dir=charts_dir, models_dir=models_dir
    )
    assert tx_res["models"]["Linear Regression"]["r2"] > 0.85
    assert tx_res["models"][tx_res["best_model"]]["r2"] > 0.99
    assert (models_dir / "revenue_predictor.joblib").exists()
    assert (charts_dir / "06_model_comparison_actual_vs_pred.png").exists()

    ts_res = forecast_monthly_revenue(
        cleaned_df, forecast_horizon=6, charts_dir=charts_dir, reports_dir=reports_dir
    )
    assert ts_res["complete_months_used"] == 35
    assert len(ts_res["forecast"]) == 6
    assert ts_res["backtest_mape_pct"] < 15.0
    assert (reports_dir / "monthly_forecast.csv").exists()
    assert (charts_dir / "07_monthly_revenue_forecast.png").exists()


def test_generated_outputs_exist() -> None:
    assert (ROOT_DIR / "data" / "cleaned_mobile_sales.csv").exists()
    assert (ROOT_DIR / "outputs" / "reports" / "eda_summary.json").exists()
    assert (ROOT_DIR / "outputs" / "reports" / "model_metrics.json").exists()
    assert (ROOT_DIR / "outputs" / "reports" / "monthly_forecast.csv").exists()
    metrics = json.loads((ROOT_DIR / "outputs" / "reports" / "model_metrics.json").read_text(encoding="utf-8"))
    assert "transaction_revenue_prediction" in metrics
    assert "monthly_revenue_forecasting" in metrics
