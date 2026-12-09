# Mobile Sales Data Analytics & Predictive Modeling

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811.svg)](Mobile_Sales_Data.pbix)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Mobile Sales Business Intelligence, Exploratory Data Analysis (EDA), and Predictive Analytics** project built on **3,835 smartphone retail transactions** across **19 Indian cities**, **5 brands**, and **15 mobile models** spanning **October 2021 – October 2024**.

This repository combines an interactive **Power BI dashboard** (`Mobile_Sales_Data.pbix`), an executive **presentation deck** (`Predictive-Analytics-on-Mobile-Sales.pptx`), and a reproducible **Python analytics & machine learning pipeline** (`src/`) with automated tests (`tests/`).

> For an exhaustive technical reference covering every dataset column, Power BI visual, data-cleaning rule, model metric, and GitHub setup step, see **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)**.

---

## Key Business Highlights

| Metric | Value |
| --- | --- |
| **Date Range** | `2021-10-09` to `2024-10-08` (36 months) |
| **Total Transactions** | `3,835` |
| **Total Units Sold** | `19,150` |
| **Total Revenue** | `₹769,204,987.97` (~₹76.92 Crore) |
| **Average Order Value (AOV)** | `₹200,574.96` |
| **Average Unit Price** | `₹40,114.04` (Range: ₹10,011.11 – ₹69,984.48) |
| **Average Customer Rating** | `3.69 / 5.0` (`60.78%` rated 4★ or 5★) |
| **Top Revenue Brand** | **Apple** (`₹16.16 Cr`, `21.01%` share), followed by **Samsung** (`₹16.00 Cr`, `20.81%`) |
| **Top Revenue Model** | **iPhone SE** (`₹5.96 Cr`, `1,430` units), followed by **OnePlus Nord** (`₹5.79 Cr`, `1,409` units) |
| **Top Revenue City** | **Delhi** (`₹20.39 Cr`, `26.51%` share), followed by **Mumbai** (`₹12.72 Cr`, `16.54%`) |
| **Most Used Payment Method** | **UPI** (`1,011` transactions, `26.36%` share) |

---

## Visual Insights

| Monthly Revenue & Units Trend | Brand & Mobile Model Performance |
| :---: | :---: |
| ![Monthly Sales Trend](outputs/charts/01_monthly_sales_trend.png) | ![Brand & Model Performance](outputs/charts/02_brand_and_model_performance.png) |

| Top Cities & Payment Mix | Model Comparison (Actual vs Predicted) |
| :---: | :---: |
| ![Top Cities & Payments](outputs/charts/03_top_cities_and_payments.png) | ![Model Comparison](outputs/charts/06_model_comparison_actual_vs_pred.png) |

---

## Predictive Modeling Results

Transaction revenue prediction uses an earliest-80% / latest-20% chronological split (3,067 train / 768 test transactions). Pre-sale features are Customer Age, Month, Day of Week, weekend indicator, Quarter, Brand, Mobile Model, City, and Payment Method.

| Model | Test R² | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: |
| Dummy Baseline (Mean) | `-0.0002` | `₹119,385.97` | `₹145,023.86` |
| Linear Regression | `0.0045` | `₹118,019.20` | `₹144,685.34` |
| Ridge Regression | `0.0046` | `₹118,020.68` | `₹144,676.32` |
| Gradient Boosting | `0.0035` | `₹118,286.95` | `₹144,752.76` |
| **Random Forest (Best)** | **`0.0136`** | **`₹118,007.08`** | **`₹144,020.27`** |

The six-month monthly-revenue backtest is chronological and recursive (held-out actuals are not used as later lag inputs). On 35 complete months, it recorded **R² = `-0.74`**, **MAE = `₹1,257,346.05`**, **RMSE = `₹1,426,970.73`**, and **MAPE = `6.29%`**. The six-month forward forecast is saved in `outputs/reports/monthly_forecast.csv`.

## Data Leakage Fix

The target, `Total Revenue`, is calculated as `Units Sold × Price Per Unit`. Those two transaction fields directly reveal revenue; price bands and other revenue/price-derived fields can also encode the target, while Customer Ratings and satisfaction are post-sale information. The audit identified the target-defining inputs in the previous model and found that its random split did not reflect forecasting future transactions.

The revised model excludes units, unit price, revenue, price bands, AOV/revenue-derived fields, ratings, and satisfaction indicators. It fits one-hot encoding and numeric scaling only on the training partition inside a sklearn pipeline, then evaluates the five models above on the latest 20% of dates. Its low R² is reported as measured rather than tuned toward the old leakage-driven score.

## Limitations

The data appears synthetic: transactions average about five units and prices are evenly spread, which may leave little predictive signal in brand, city, or calendar fields. The monthly forecast is based on only 35 complete months, so its backtest and projections should be interpreted cautiously.

---

## Repository Structure

```text
Mobile sales/
├── Mobile Sales Data.xlsx               # Raw dataset (3,835 transactions + city reference sheet)
├── Mobile_Sales_Data.pbix               # Power BI Desktop interactive dashboard (16 visuals)
├── Predictive-Analytics-on-Mobile-Sales.pptx  # 10-slide executive presentation deck
├── assets/
│   └── mobile-phone-store-logo-you-can-use-many-purpose-such-new-project-presentation-document-website-etc-smartphone-shop-template-148053896.webp
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py                 # Data quality audit, Day Name standardization & feature engineering
│   ├── eda_analysis.py                  # KPI aggregation & 5 publication-grade EDA charts
│   ├── predictive_modeling.py           # Regression benchmark + 6-month Ridge time-series forecaster
│   └── run_pipeline.py                  # Single-command end-to-end orchestrator
├── tests/
│   └── test_pipeline.py                 # Automated pytest suite (6 tests)
├── data/
│   └── cleaned_mobile_sales.csv         # Cleaned & enriched dataset generated by pipeline
├── outputs/
│   ├── charts/                          # 7 generated PNG charts (EDA + Modeling + Forecast)
│   ├── models/                          # Saved scikit-learn model (revenue_predictor.joblib)
│   └── reports/                         # JSON audit/KPI/model reports & monthly_forecast.csv
├── PROJECT_OVERVIEW.md                  # Complete end-to-end project documentation
├── requirements.txt                     # Python dependencies
├── LICENSE                              # MIT License
└── .gitignore                           # Git ignore rules
```

---

## Quickstart

### 1. Clone & Set Up Environment
```bash
git clone <your-github-repo-url>
cd "Mobile sales"
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Analytics & ML Pipeline
```bash
python -m src.run_pipeline
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Explore the Power BI Dashboard
Open `Mobile_Sales_Data.pbix` in **Microsoft Power BI Desktop** to interact with all KPI cards, city map, brand/model/payment slicers, and trend visuals.
