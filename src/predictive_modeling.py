"""Predictive analytics and sales forecasting models for Mobile Sales Data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((np.asarray(y_true) - y_pred) / np.clip(np.asarray(y_true), 1e-6, None))) * 100)
    return {
        "r2": round(r2, 4),
        "mae_inr": round(mae, 2),
        "rmse_inr": round(rmse, 2),
        "mape_pct": round(mape, 2),
    }


def train_transaction_revenue_models(
    df: pd.DataFrame,
    charts_dir: str | Path = "outputs/charts",
    models_dir: str | Path = "outputs/models",
) -> dict[str, Any]:
    """Train and compare regression models predicting transaction-level Total Revenue."""
    numeric_features = [
        "Units Sold",
        "Price Per Unit",
        "Customer Age",
        "Customer Ratings",
        "Month",
        "Day_of_Week_Num",
    ]
    categorical_features = ["Brand", "Mobile Model", "City", "Payment Method"]

    X = df[numeric_features + categorical_features]
    y = df["Total Revenue"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }

    results: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        results[name] = _regression_metrics(y_test, y_pred)
        predictions[name] = y_pred
        trained_pipelines[name] = pipe

    best_model_name = max(results, key=lambda k: results[k]["r2"])
    best_pipe = trained_pipelines[best_model_name]

    # Save best model artifact
    model_out_dir = Path(models_dir)
    model_out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_out_dir / "revenue_predictor.joblib"
    joblib.dump(best_pipe, best_model_path)

    # Extract feature importances from Gradient Boosting / Random Forest
    feature_names = best_pipe.named_steps["preprocessor"].get_feature_names_out()
    model_step = best_pipe.named_steps["model"]
    top_features: list[dict[str, float | str]] = []
    if hasattr(model_step, "feature_importances_"):
        importances = model_step.feature_importances_
        ranked = sorted(zip(feature_names, importances), key=lambda x: -x[1])[:10]
        top_features = [
            {"feature": str(fname), "importance": round(float(imp), 4)}
            for fname, imp in ranked
        ]

    # Plot Actual vs Predicted comparison (Linear Regression vs Best Model)
    out_charts = Path(charts_dir)
    out_charts.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, m_name, color in [
        (axes[0], "Linear Regression", "#1f77b4"),
        (axes[1], best_model_name, "#2ca02c"),
    ]:
        preds = predictions[m_name]
        metrics = results[m_name]
        ax.scatter(y_test / 1e5, preds / 1e5, alpha=0.45, s=18, color=color, edgecolors="none")
        max_val = max(float(y_test.max()), float(preds.max())) / 1e5
        ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Ideal Fit (y = x)")
        ax.set_title(f"{m_name}\nR² = {metrics['r2']:.4f} | MAE = ₹{metrics['mae_inr']:,.0f}")
        ax.set_xlabel("Actual Revenue (₹ Lakhs)")
        ax.set_ylabel("Predicted Revenue (₹ Lakhs)")
        ax.legend()

    plt.tight_layout()
    chart_path = out_charts / "06_model_comparison_actual_vs_pred.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "models": results,
        "best_model": best_model_name,
        "best_model_artifact": str(best_model_path).replace("\\", "/"),
        "top_features": top_features,
        "chart_path": str(chart_path).replace("\\", "/"),
    }


def forecast_monthly_revenue(
    df: pd.DataFrame,
    forecast_horizon: int = 6,
    charts_dir: str | Path = "outputs/charts",
    reports_dir: str | Path = "outputs/reports",
) -> dict[str, Any]:
    """Build a monthly revenue forecasting model on complete calendar months and project forward."""
    monthly = (
        df.groupby("Year_Month", as_index=False)
        .agg(
            transactions=("Transaction ID", "count"),
            units_sold=("Units Sold", "sum"),
            total_revenue=("Total Revenue", "sum"),
        )
        .sort_values("Year_Month")
        .reset_index(drop=True)
    )

    # Filter out partial boundary months (< 85 transactions) so trend isn't distorted
    complete_monthly = monthly[monthly["transactions"] >= 85].copy().reset_index(drop=True)
    complete_monthly["period"] = pd.PeriodIndex(complete_monthly["Year_Month"], freq="M")
    complete_monthly["month_num"] = complete_monthly["period"].dt.month
    complete_monthly["t_idx"] = np.arange(len(complete_monthly))
    complete_monthly["sin_month"] = np.sin(2 * np.pi * complete_monthly["month_num"] / 12.0)
    complete_monthly["cos_month"] = np.cos(2 * np.pi * complete_monthly["month_num"] / 12.0)
    complete_monthly["lag_1"] = complete_monthly["total_revenue"].shift(1)
    complete_monthly["lag_2"] = complete_monthly["total_revenue"].shift(2)
    complete_monthly["rolling_3"] = complete_monthly["total_revenue"].shift(1).rolling(3).mean()

    model_df = complete_monthly.dropna().reset_index(drop=True)
    feature_cols = ["t_idx", "sin_month", "cos_month", "lag_1", "lag_2", "rolling_3"]

    # Chronological 80/20 split for time-series evaluation
    split_idx = max(int(len(model_df) * 0.8), len(model_df) - 6)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    ts_model = Pipeline(
        steps=[("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))]
    )
    ts_model.fit(train_df[feature_cols], train_df["total_revenue"])
    test_preds = ts_model.predict(test_df[feature_cols])

    mae = float(mean_absolute_error(test_df["total_revenue"], test_preds))
    rmse = float(np.sqrt(mean_squared_error(test_df["total_revenue"], test_preds)))
    mape = float(
        np.mean(
            np.abs((test_df["total_revenue"].values - test_preds) / test_df["total_revenue"].values)
        )
        * 100
    )

    # Refit on all complete months for forward forecasting
    ts_model.fit(model_df[feature_cols], model_df["total_revenue"])

    history_revs = list(complete_monthly["total_revenue"].astype(float))
    last_period = complete_monthly["period"].iloc[-1]
    last_t = int(complete_monthly["t_idx"].iloc[-1])

    future_rows: list[dict[str, Any]] = []
    for step in range(1, forecast_horizon + 1):
        next_period = last_period + step
        next_t = last_t + step
        m_num = next_period.month
        lag_1 = history_revs[-1]
        lag_2 = history_revs[-2]
        rolling_3 = float(np.mean(history_revs[-3:]))
        X_next = pd.DataFrame(
            [
                {
                    "t_idx": next_t,
                    "sin_month": np.sin(2 * np.pi * m_num / 12.0),
                    "cos_month": np.cos(2 * np.pi * m_num / 12.0),
                    "lag_1": lag_1,
                    "lag_2": lag_2,
                    "rolling_3": rolling_3,
                }
            ]
        )
        pred_rev = float(ts_model.predict(X_next)[0])
        history_revs.append(pred_rev)
        future_rows.append(
            {
                "Year_Month": str(next_period),
                "forecasted_revenue_inr": round(pred_rev, 2),
                "lower_bound_inr": round(pred_rev - 1.96 * rmse, 2),
                "upper_bound_inr": round(pred_rev + 1.96 * rmse, 2),
            }
        )

    forecast_df = pd.DataFrame(future_rows)
    out_reports = Path(reports_dir)
    out_reports.mkdir(parents=True, exist_ok=True)
    forecast_csv = out_reports / "monthly_forecast.csv"
    forecast_df.to_csv(forecast_csv, index=False)

    # Plot historical + test fit + future forecast
    out_charts = Path(charts_dir)
    out_charts.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 5.5))

    ax.plot(
        complete_monthly["Year_Month"],
        complete_monthly["total_revenue"] / 1e6,
        marker="o",
        label="Historical Complete Months",
        color="#1f77b4",
    )
    ax.plot(
        test_df["Year_Month"],
        test_preds / 1e6,
        marker="s",
        linestyle="--",
        label="Backtest Predictions",
        color="#ff7f0e",
    )
    ax.plot(
        forecast_df["Year_Month"],
        forecast_df["forecasted_revenue_inr"] / 1e6,
        marker="^",
        linestyle="-",
        linewidth=2,
        label=f"{forecast_horizon}-Month Forward Forecast",
        color="#2ca02c",
    )
    ax.fill_between(
        forecast_df["Year_Month"],
        forecast_df["lower_bound_inr"] / 1e6,
        forecast_df["upper_bound_inr"] / 1e6,
        color="#2ca02c",
        alpha=0.15,
        label="95% Confidence Band (±1.96 RMSE)",
    )
    ax.set_title("Monthly Mobile Sales Revenue: Historical Backtest & 6-Month Forecast")
    ax.set_xlabel("Month (YYYY-MM)")
    ax.set_ylabel("Revenue (₹ Millions)")
    plt.xticks(rotation=60, ha="right")
    ax.legend()
    plt.tight_layout()
    chart_path = out_charts / "07_monthly_revenue_forecast.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "complete_months_used": len(complete_monthly),
        "excluded_partial_months": monthly[monthly["transactions"] < 85]["Year_Month"].tolist(),
        "backtest_months": len(test_df),
        "backtest_mae_inr": round(mae, 2),
        "backtest_rmse_inr": round(rmse, 2),
        "backtest_mape_pct": round(mape, 2),
        "forecast_horizon_months": forecast_horizon,
        "forecast": future_rows,
        "forecast_csv": str(forecast_csv).replace("\\", "/"),
        "chart_path": str(chart_path).replace("\\", "/"),
    }


def run_predictive_modeling(
    cleaned_csv: str | Path = "data/cleaned_mobile_sales.csv",
    metrics_json: str | Path = "outputs/reports/model_metrics.json",
    charts_dir: str | Path = "outputs/charts",
    reports_dir: str | Path = "outputs/reports",
    models_dir: str | Path = "outputs/models",
) -> dict[str, Any]:
    """Run all predictive modeling tasks and export metrics, models, and charts."""
    df = pd.read_csv(cleaned_csv)

    tx_results = train_transaction_revenue_models(
        df, charts_dir=charts_dir, models_dir=models_dir
    )
    ts_results = forecast_monthly_revenue(
        df, forecast_horizon=6, charts_dir=charts_dir, reports_dir=reports_dir
    )

    payload = {
        "transaction_revenue_prediction": tx_results,
        "monthly_revenue_forecasting": ts_results,
    }

    out_path = Path(metrics_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    results = run_predictive_modeling()
    print(json.dumps(results, indent=2))
