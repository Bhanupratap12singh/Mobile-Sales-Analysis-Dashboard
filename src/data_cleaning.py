"""Data loading, quality auditing, cleaning, and feature engineering for Mobile Sales Data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

DAY_NAME_MAP: dict[str, str] = {
    "Mon": "Monday",
    "Tue": "Tuesday",
    "Wed": "Wednesday",
    "Thu": "Thursday",
    "Fri": "Friday",
    "Sat": "Saturday",
    "Sun": "Sunday",
}

EXPECTED_COLUMNS: list[str] = [
    "Transaction ID",
    "Day",
    "Month",
    "Year",
    "Day Name",
    "Brand",
    "Units Sold",
    "Price Per Unit",
    "Customer Name",
    "Customer Age",
    "City",
    "Payment Method",
    "Customer Ratings",
    "Mobile Model",
]


def load_raw_data(excel_path: str | Path) -> pd.DataFrame:
    """Load the primary transactions sheet from the Excel workbook."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_excel(path, sheet_name="Sheet1")
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")
    return df


def _categorize_price(price: float) -> str:
    """Bucket unit price (INR) into market segments."""
    if price <= 25_000:
        return "Budget (<= ₹25K)"
    if price <= 50_000:
        return "Mid-Range (₹25K–₹50K)"
    return "Premium (> ₹50K)"


def _categorize_age(age: int) -> str:
    """Group customer age into demographic brackets."""
    if age <= 25:
        return "18-25 (Gen Z)"
    if age <= 35:
        return "26-35 (Young Adult)"
    if age <= 45:
        return "36-45 (Mid-Career)"
    return "46-60 (Mature)"


def clean_sales_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw sales records, fix formatting inconsistencies, and engineer analytics features."""
    cleaned = df.copy()

    raw_rows = len(cleaned)
    raw_nulls = int(cleaned.isna().sum().sum())
    duplicate_tx = int(cleaned.duplicated(subset=["Transaction ID"]).sum())

    # Strip whitespace on object/string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Standardize abbreviated Day Name values (e.g., Sat -> Saturday)
    abbreviated_count = int(cleaned["Day Name"].isin(DAY_NAME_MAP.keys()).sum())
    cleaned["Day Name"] = cleaned["Day Name"].replace(DAY_NAME_MAP)

    # Round floating-point precision artifacts in Price Per Unit
    cleaned["Price Per Unit"] = pd.to_numeric(cleaned["Price Per Unit"], errors="raise").round(2)
    cleaned["Units Sold"] = pd.to_numeric(cleaned["Units Sold"], errors="raise").astype(int)
    cleaned["Customer Age"] = pd.to_numeric(cleaned["Customer Age"], errors="raise").astype(int)
    cleaned["Customer Ratings"] = pd.to_numeric(
        cleaned["Customer Ratings"], errors="raise"
    ).astype(int)

    # Drop exact duplicate Transaction IDs if any appear in future refreshes
    if duplicate_tx > 0:
        cleaned = cleaned.drop_duplicates(subset=["Transaction ID"], keep="first")

    # Build canonical Date column and verify Day Name alignment
    cleaned["Date"] = pd.to_datetime(
        dict(year=cleaned["Year"], month=cleaned["Month"], day=cleaned["Day"]),
        errors="raise",
    )
    computed_day_name = cleaned["Date"].dt.day_name()
    day_name_mismatches = int((cleaned["Day Name"] != computed_day_name).sum())
    cleaned["Day Name"] = computed_day_name

    # Engineered business & temporal features
    cleaned["Total Revenue"] = (cleaned["Units Sold"] * cleaned["Price Per Unit"]).round(2)
    cleaned["Year_Month"] = cleaned["Date"].dt.to_period("M").astype(str)
    cleaned["Quarter"] = "Q" + cleaned["Date"].dt.quarter.astype(str)
    cleaned["Day_of_Week_Num"] = cleaned["Date"].dt.dayofweek
    cleaned["Is_Weekend"] = cleaned["Day_of_Week_Num"].isin([5, 6])
    cleaned["Price_Segment"] = cleaned["Price Per Unit"].apply(_categorize_price)
    cleaned["Age_Group"] = cleaned["Customer Age"].apply(_categorize_age)
    cleaned["Is_Satisfied"] = cleaned["Customer Ratings"] >= 4

    cleaned = cleaned.sort_values(["Date", "Transaction ID"]).reset_index(drop=True)

    quality_report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(cleaned),
        "raw_missing_cells": raw_nulls,
        "cleaned_missing_cells": int(cleaned.isna().sum().sum()),
        "duplicate_transactions_removed": duplicate_tx,
        "abbreviated_day_names_standardized": abbreviated_count,
        "day_name_date_mismatches_corrected": day_name_mismatches,
        "date_range": {
            "start": cleaned["Date"].min().strftime("%Y-%m-%d"),
            "end": cleaned["Date"].max().strftime("%Y-%m-%d"),
        },
        "unique_brands": int(cleaned["Brand"].nunique()),
        "unique_models": int(cleaned["Mobile Model"].nunique()),
        "unique_cities": int(cleaned["City"].nunique()),
    }
    return cleaned, quality_report


def run_cleaning(
    input_excel: str | Path = "Mobile Sales Data.xlsx",
    output_csv: str | Path = "data/cleaned_mobile_sales.csv",
    report_json: str | Path = "outputs/reports/data_quality_report.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute end-to-end cleaning and persist cleaned CSV and quality audit JSON."""
    raw_df = load_raw_data(input_excel)
    cleaned_df, report = clean_sales_data(raw_df)

    out_csv_path = Path(output_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_csv_path, index=False)

    out_report_path = Path(report_json)
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return cleaned_df, report


if __name__ == "__main__":
    df_clean, audit = run_cleaning()
    print(f"Cleaned {len(df_clean)} rows -> data/cleaned_mobile_sales.csv")
    print(json.dumps(audit, indent=2))
