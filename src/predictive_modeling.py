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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns known only at/after sale or directly derived from target/price/units (must NEVER be features)
LEAKY_COLUMNS: set[str] = {
    "Total Revenue",
    "Units Sold",
    "Price Per Unit",
    "Customer Ratings",
    "Price_Segment",
    "Price Band",
    "AOV",
    "Average Order Value",
    "Revenue Per Unit",
    "Revenue Share",
    "Is_Satisfied",
}

# Strictly pre-sale features known prior to transaction completion
PRE_SALE_NUMERIC_FEATURES: list[str] = [
    "Customer Age",
    "Month",
    "Day_of_Week_Num",
    "Is_Weekend",
]

PRE_SALE_CATEGORICAL_FEATURES: list[str] = [
    "Brand",
    "Mobile Model",
    "City",
    "Payment Method",
    "Quarter",
]

PRE_SALE_FEATURES: list[str] = PRE_SALE_NUMERIC_FEATURES + PRE_SALE_CATEGORICAL_FEATURES


def _regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics (R2, MAE, RMSE, MAPE)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(
        np.mean(
            np.abs((np.asarray(y_true) - y_pred) / np.clip(np.asarray(y_true), 1e-6, None))
        )
        * 100
    )
    return {
        "r2": round(r2, 4),
        "mae_inr": round(mae, 2),
        "rmse_inr": round(rmse, 2),
        "mape_pct": round(mape, 2),
    }


def split_chronologically(
    df: pd.DataFrame, train_frac: float = 0.80
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split transactions strictly chronologically so max(train Date) < min(test Date)."""
    ordered = df.copy()
    ordered["Date"] = pd.to_datetime(ordered["Date"])
    ordered = ordered.sort_values(["Date", "Transaction ID"]).reset_index(drop=True)

    split_pos = int(len(ordered) * train_frac)
    cutoff_date = ordered["Date"].iloc[split_pos]

    train_df = ordered[ordered["Date"] < cutoff_date].copy()
    test_df = ordered[ordered["Date"] >= cutoff_date].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Chronological split produced an empty train or test partition.")
    if train_df["Date"].max() >= test_df["Date"].min():
        raise AssertionError("Chronological split violated: train dates overlap test dates.")

    return train_df, test_df


def train_transaction_revenue_models(
    df: pd.DataFrame,
    charts_dir: str | Path = "outputs/charts",
    models_dir: str | Path = "outputs/models",
) -> dict[str, Any]:
    """Train and evaluate leak-free pre-sale models predicting transaction Total Revenue."""
    overlap = set(PRE_SALE_FEATURES).intersection(LEAKY_COLUMNS)
    if overlap:
        raise ValueError(f"Leaking columns detected in feature list: {sorted(overlap)}")

    work_df = df.copy()
    work_df["Is_Weekend"] = work_df["Is_Weekend"].astype(int)

    train_df, test_df = split_chronologically(work_df, train_frac=0.80)

    X_train = train_df[PRE_SALE_FEATURES]
    y_train = train_df["Total Revenue"]
    X_test = test_df[PRE_SALE_FEATURES]
    y_test = test_df["Total Revenue"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), PRE_SALE_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), PRE_SALE_CATEGORICAL_FEATURES),
        ]
    )

    candidates = {
        "Dummy Baseline (Mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
    }

    results: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(steps=[("preprocessor", clone(preprocessor)), ("model", estimator)])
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

    # Extract feature importances from Random Forest (or best tree model) for interpretability
    rf_pipe = trained_pipelines["Random Forest"]
    feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda x: -x[1])[:10]
    top_rf_features = [
        {"feature": str(fname), "importance": round(float(imp), 4)}
        for fname, imp in ranked
    ]

    # Plot Model RMSE comparison & Actual vs Predicted (with Dummy Mean reference)
    out_charts = Path(charts_dir)
    out_charts.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    model_names = list(results.keys())
    rmses = [results[m]["rmse_inr"] / 1e3 for m in model_names]
    r2s = [results[m]["r2"] for m in model_names]
    colors = ["#7f7f7f" if "Dummy" in m else "#1f77b4" for m in model_names]
    bars = axes[0].barh(model_names, rmses, color=colors)
    axes[0].set_title("Pre-Sale Revenue Prediction: Test RMSE by Model")
    axes[0].set_xlabel("Test RMSE (₹ Thousands) — Lower is Better")
    axes[0].invert_yaxis()
    for bar, r2_val, rmse_val in zip(bars, r2s, rmses):
        axes[0].text(
            bar.get_width() + max(rmses) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"₹{rmse_val:,.1f}K (R²={r2_val:.4f})",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max(rmses) * 1.38)

    # Right panel: Actual vs Predicted for Ridge Regression & Random Forest vs Dummy Mean
    dummy_mean = float(predictions["Dummy Baseline (Mean)"][0]) / 1e5
    axes[1].scatter(
        y_test / 1e5,
        predictions["Ridge Regression"] / 1e5,
        alpha=0.35,
        s=18,
        color="#1f77b4",
        label=f"Ridge (R²={results['Ridge Regression']['r2']:.4f})",
    )
    axes[1].scatter(
        y_test / 1e5,
        predictions["Random Forest"] / 1e5,
        alpha=0.35,
        s=18,
        color="#2ca02c",
        label=f"Random Forest (R²={results['Random Forest']['r2']:.4f})",
    )
    axes[1].axhline(
        dummy_mean,
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.5,
        label=f"Dummy Mean (₹{dummy_mean:.2f}L)",
    )
    max_val = float(y_test.max()) / 1e5
    axes[1].plot([0, max_val], [0, max_val], "r--", linewidth=1.3, label="Ideal Fit (y = x)")
    axes[1].set_title("Chronological Test Set: Actual vs. Predicted Revenue")
    axes[1].set_xlabel("Actual Revenue (₹ Lakhs)")
    axes[1].set_ylabel("Predicted Revenue (₹ Lakhs)")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    chart_path = out_charts / "06_model_comparison_actual_vs_pred.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "split_strategy": "chronological",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_date_range": {
            "start": train_df["Date"].min().strftime("%Y-%m-%d"),
            "end": train_df["Date"].max().strftime("%Y-%m-%d"),
        },
        "test_date_range": {
            "start": test_df["Date"].min().strftime("%Y-%m-%d"),
            "end": test_df["Date"].max().strftime("%Y-%m-%d"),
        },
        "features_used": PRE_SALE_FEATURES,
        "excluded_leaky_features": sorted(LEAKY_COLUMNS),
        "models": results,
        "best_model": best_model_name,
        "best_model_artifact": str(best_model_path).replace("\\", "/"),
        "top_rf_features": top_rf_features,
        "chart_path": str(chart_path).replace("\\", "/"),
    }


def forecast_monthly_revenue(
    df: pd.DataFrame,
    forecast_horizon: int = 6,
    charts_dir: str | Path = "outputs/charts",
    reports_dir: str | Path = "outputs/reports",
) -> dict[str, Any]:
    """Build a leak-free monthly revenue forecasting model on complete calendar months."""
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

    # Exclude partial boundary months (dataset starts 2021-10-09 and ends 2024-10-08)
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

    # Chronological 6-month holdout backtest (train strictly before test months)
    split_idx = max(int(len(model_df) * 0.8), len(model_df) - 6)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    ts_model = Pipeline(
        steps=[("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))]
    )
    ts_model.fit(train_df[feature_cols], train_df["total_revenue"])

    # Roll the holdout forward recursively: only training history and prior
    # predictions are available when forecasting later test months.
    history_revs = complete_monthly.loc[
        complete_monthly["Year_Month"] < test_df.iloc[0]["Year_Month"], "total_revenue"
    ].astype(float).tolist()
    test_predictions: list[float] = []
    for row in test_df.itertuples(index=False):
        test_features = pd.DataFrame(
            [
                {
                    "t_idx": row.t_idx,
                    "sin_month": row.sin_month,
                    "cos_month": row.cos_month,
                    "lag_1": history_revs[-1],
                    "lag_2": history_revs[-2],
                    "rolling_3": float(np.mean(history_revs[-3:])),
                }
            ],
            columns=feature_cols,
        )
        prediction = float(ts_model.predict(test_features)[0])
        test_predictions.append(prediction)
        history_revs.append(prediction)
    test_preds = np.asarray(test_predictions)

    mae = float(mean_absolute_error(test_df["total_revenue"], test_preds))
    rmse = float(np.sqrt(mean_squared_error(test_df["total_revenue"], test_preds)))
    r2 = float(r2_score(test_df["total_revenue"], test_preds))
    mape = float(
        np.mean(
            np.abs((test_df["total_revenue"].values - test_preds) / test_df["total_revenue"].values)
        )
        * 100
    )

    # Refit on all complete historical months only after backtest evaluation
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

    # Plot historical + backtest + future forecast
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
        "backtest_r2": round(r2, 4),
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
