# Complete Project Overview: Mobile Sales Data Analytics & Predictive Modeling

This document serves as the **single comprehensive reference** for everything inside this repository—covering the business context, dataset schema, data quality fixes, Power BI dashboard architecture, presentation alignment, Exploratory Data Analysis (EDA) insights, machine learning models, reproducible Python pipeline, test coverage, and GitHub publishing workflow.

---

## 1. Executive Summary

The **Mobile Sales Data Analytics & Predictive Modeling** project analyzes multi-year smartphone retail sales across India to answer three core business questions:
1. **Descriptive Analytics (What happened?)**: How do revenue, unit volume, pricing, payment methods, and customer ratings distribute across brands, models, cities, and time?
2. **Business Intelligence (How can stakeholders explore it?)**: Provide an interactive **Power BI dashboard** (`Mobile_Sales_Data.pbix`) with dynamic slicing by month, brand, model, payment method, and day of week.
3. **Predictive Analytics (What drives revenue & what comes next?)**: Quantify revenue drivers using regression models (`Linear Regression`, `Ridge`, `Random Forest`, `Gradient Boosting`) and forecast future monthly sales revenue over a 6-month horizon.

---

## 2. Repository Inventory

| File / Folder | Type | Purpose |
| --- | --- | --- |
| `Mobile Sales Data.xlsx` | Source Data | Raw Excel workbook containing `Sheet1` (3,835 sales transactions) and `Sheet2` (30 Indian city names). |
| `Mobile_Sales_Data.pbix` | BI Dashboard | Power BI Desktop report with 1 report page, 16 visual containers, embedded data model (`Sales_Data`), and custom store branding. |
| `Predictive-Analytics-on-Mobile-Sales.pptx` | Presentation | 10-slide overview deck ("DS401 - Advanced Analytics") introducing predictive analytics, methodology, and insights. |
| `assets/mobile-phone-store-logo-you-can-use-many-purpose-such-new-project-presentation-document-website-etc-smartphone-shop-template-148053896.webp` | Brand Asset | Smartphone store logo image embedded in the Power BI dashboard header. |
| `src/data_cleaning.py` | Python Module | Audits raw Excel data, fixes inconsistencies, engineers features, exports `data/cleaned_mobile_sales.csv` and `outputs/reports/data_quality_report.json`. |
| `src/eda_analysis.py` | Python Module | Aggregates KPIs and multi-dimensional tables into `outputs/reports/eda_summary.json` and generates 5 EDA charts (`01`–`05`). |
| `src/predictive_modeling.py` | Python Module | Trains & evaluates 5 leak-free regression models + a recursive 6-month Ridge time-series forecaster; saves the model, metrics, forecast, and 2 charts (`06`–`07`). |
| `src/run_pipeline.py` | CLI Runner | Runs cleaning -> EDA -> modeling in one command (`python -m src.run_pipeline`). |
| `tests/test_pipeline.py` | Test Suite | 6 `pytest` tests verifying raw schema, cleaning invariants, KPI totals, leakage-safe features, chronological splitting, and end-to-end outputs. |
| `data/cleaned_mobile_sales.csv` | Generated Data | Clean, analysis-ready dataset with 22 columns (14 raw + 8 engineered). |
| `outputs/charts/*.png` | Generated Visuals | 7 high-resolution (150 DPI) PNG visualizations for reports and GitHub README. |
| `outputs/reports/*.json, *.csv` | Generated Reports | Machine-readable audit, EDA, model metrics, and 6-month forecast CSV. |
| `outputs/models/revenue_predictor.joblib` | Saved Model | Serialized scikit-learn pipeline (`ColumnTransformer` + `RandomForestRegressor`, generated locally and excluded from Git via `.gitignore`). |
| `.github/workflows/ci.yml` | CI Workflow | GitHub Actions workflow running `python -m src.run_pipeline` and `pytest -v` on pushes and PRs. |
| `README.md` | Documentation | Concise GitHub landing page with key findings, chart gallery, and quickstart commands. |
| `PROJECT_OVERVIEW.md` | Documentation | This exhaustive reference file documenting every detail of the project. |
| `requirements.txt` | Dependencies | Python package requirements (`pandas`, `numpy`, `openpyxl`, `scikit-learn`, `matplotlib`, `seaborn`, `pytest`). |
| `LICENSE` | Legal | MIT License. |
| `.gitignore` | Git Config | Excludes `.venv/`, `__pycache__/`, `.pytest_cache/`, IDE configs, and Office/OS temp files. |

---

## 3. Dataset Schema & Data Dictionary

### 3.1 Raw Columns (`Mobile Sales Data.xlsx` → `Sheet1`, 3,835 rows)

| Column | Type | Description | Observed Range / Cardinality |
| --- | --- | --- | --- |
| `Transaction ID` | Integer | Unique identifier per sale | `1` to `3835` (0 duplicates) |
| `Day` | Integer | Day of month | `1` to `31` |
| `Month` | Integer | Calendar month | `1` to `12` |
| `Year` | Integer | Calendar year | `2021` to `2024` |
| `Day Name` | String | Day of week label | 7 days (had 23 abbreviated entries pre-cleaning) |
| `Brand` | String | Smartphone manufacturer | 5 brands: `Apple`, `Samsung`, `OnePlus`, `Vivo`, `Xiaomi` |
| `Units Sold` | Integer | Quantity purchased in transaction | `1` to `9` (mean `4.99`) |
| `Price Per Unit` | Float | Unit selling price in INR (`₹`) | `₹10,011.11` to `₹69,984.48` (mean `₹40,114.04`) |
| `Customer Name` | String | Customer full name | `988` unique names |
| `Customer Age` | Integer | Customer age in years | `18` to `59` (mean `38.10`) |
| `City` | String | Indian retail city | `19` unique cities |
| `Payment Method` | String | Payment channel | 4 methods: `UPI`, `Debit Card`, `Credit Card`, `Cash` |
| `Customer Ratings` | Integer | Post-purchase satisfaction score | `1` to `5` (mean `3.69`) |
| `Mobile Model` | String | Specific phone model | `15` models (3 per brand) |

### 3.2 Engineered Columns (`data/cleaned_mobile_sales.csv`)

| Column | Formula / Logic | Purpose |
| --- | --- | --- |
| `Date` | `YYYY-MM-DD` from `Year`, `Month`, `Day` | Enables time-series sorting, filtering, and date validation |
| `Total Revenue` | `round(Units Sold * Price Per Unit, 2)` | Transaction-level revenue target (`₹`) |
| `Year_Month` | `YYYY-MM` period string | Monthly trend aggregation and forecasting |
| `Quarter` | `Q1`–`Q4` | Quarterly seasonality analysis |
| `Day_of_Week_Num` | `0` (Monday) to `6` (Sunday) | Numerical weekday encoding for ML and correlation |
| `Is_Weekend` | `True` if Saturday/Sunday else `False` | Weekend vs. weekday demand comparison |
| `Price_Segment` | `Budget (<= ₹25K)`, `Mid-Range (₹25K–₹50K)`, `Premium (> ₹50K)` | Price-tier segmentation in INR |
| `Age_Group` | `18-25 (Gen Z)`, `26-35 (Young Adult)`, `36-45 (Mid-Career)`, `46-60 (Mature)` | Customer demographic segmentation |
| `Is_Satisfied` | `Customer Ratings >= 4` | Binary customer satisfaction indicator (`60.78%` satisfied) |

---

## 4. Data Quality Audit & Cleaning Rules

Running `src/data_cleaning.py` performs the following verified checks and repairs:
1. **Missing & Duplicate Check**: Confirmed `0` missing cells across all `3,835 × 14` raw cells and `0` duplicate `Transaction ID`s.
2. **Day Name Standardization**: Fixed `23` abbreviated `Day Name` entries (`Mon`, `Tue`, `Wed`, `Thu`, `Fri`, `Sat`, `Sun`) into canonical full names (`Monday`–`Sunday`) and cross-verified all `3,835` rows against the true calendar `Date` (`0` date-weekday mismatches after normalization).
3. **Floating-Point Artifact Cleanup**: Rounded `Price Per Unit` to 2 decimal places (removing IEEE-754 representation tails such as `10174.700000000001`).
4. **Partial Boundary Month Identification**: Observed that the dataset begins on `2021-10-09` (`78` transactions in `2021-10`) and ends on `2024-10-08` (`30` transactions in `2024-10`). Full calendar months average ~`106` transactions/month, so time-series forecasting explicitly excludes `2021-10` and `2024-10` to avoid false trend drops.

---

## 5. Power BI Dashboard Breakdown (`Mobile_Sales_Data.pbix`)

The Power BI report connects to the `Sales_Data` table and exposes **16 visuals** on `Page 1`:
- **KPI Card Visual** (`cardVisual`): `Total Sales`, `Total Quantity`, `Transactions`, `Average`
- **Geographic Map** (`map`): `Total Sales` sized by `City`
- **Time-Series Line Chart** (`lineChart`): `Total Quantity` across `Month` and `Day` hierarchy
- **Clustered Column Chart** (`clusteredColumnChart`): `Total Sales` by `Mobile Model`
- **Pie Chart** (`pieChart`): `Transactions` share by `Payment Method`
- **Funnel Chart** (`funnel`): `Customer Ratings` distribution
- **Stacked Area Chart** (`stackedAreaChart`): `Total Sales` by `Day Name`
- **Summary Table** (`tableEx`): `Brand`, `Total Quantity`, `Total Sales`, `Transactions`
- **Interactive Slicers** (`advancedSlicerVisual` + 4 `slicer` visuals): `Month`, `Mobile Model`, `Payment Method`, `Brand`, `Day Name`
- **Branding & Layout**: 2 structural shape containers + embedded store logo (`image`).

---

## 6. Exploratory Data Analysis (EDA) Findings

### 6.1 Brand Performance
| Brand | Transactions | Units Sold | Total Revenue (INR) | Revenue Share | Avg Unit Price | Avg Rating |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple** | 783 | 3,932 | ₹161,615,729.97 | 21.01% | ₹40,996.96 | 3.71 |
| **Samsung** | 775 | 3,923 | ₹160,038,054.50 | 20.81% | ₹40,343.89 | 3.70 |
| **OnePlus** | 768 | 3,830 | ₹153,719,438.84 | 19.98% | ₹40,041.72 | 3.68 |
| **Vivo** | 766 | 3,801 | ₹150,078,427.83 | 19.51% | ₹39,435.85 | 3.65 |
| **Xiaomi** | 743 | 3,664 | ₹143,753,336.83 | 18.69% | ₹39,717.76 | 3.72 |

### 6.2 Top 5 Cities by Revenue
1. **Delhi**: ₹203,883,475.85 (`26.51%` of total revenue, `1,008` transactions)
2. **Mumbai**: ₹127,191,279.71 (`16.54%` of total revenue, `654` transactions)
3. **Ranchi**: ₹31,018,767.25 (`4.03%`)
4. **Chennai**: ₹30,759,533.53 (`4.00%`)
5. **Rajkot**: ₹27,326,700.55 (`3.55%`)

> **Key Concentration Insight**: Delhi and Mumbai alone generate **43.05%** (`₹33.11 Crore`) of total revenue across all 19 cities.

### 6.3 Price Segment & Payment Method Mix
- **Price Segments**:
  - `Premium (> ₹50K)`: `₹38.43 Cr` (`1,295` transactions, `6,415` units)
  - `Mid-Range (₹25K–₹50K)`: `₹30.75 Cr` (`1,632` transactions, `8,230` units — **highest volume tier**)
  - `Budget (<= ₹25K)`: `₹7.74 Cr` (`908` transactions, `4,505` units)
- **Payment Methods**:
  - `UPI`: `1,011` transactions (`26.36%`, `₹20.17 Cr`)
  - `Debit Card`: `948` transactions (`24.72%`, `₹19.57 Cr`)
  - `Credit Card`: `947` transactions (`24.69%`, `₹18.67 Cr`)
  - `Cash`: `929` transactions (`24.22%`, `₹18.51 Cr`)

### 6.4 Yearly & Day-of-Week Trends
- **Yearly Revenue**: `2021` (Oct–Dec only): `₹5.88 Cr` (`296` tx) | `2022`: `₹26.20 Cr` (`1,281` tx) | `2023`: `₹25.33 Cr` (`1,285` tx) | `2024` (Jan–Oct 8): `₹19.51 Cr` (`973` tx).
- **Peak Day of Week**: **Saturday** leads with `₹11.46 Cr` (`564` transactions, `2,852` units), followed closely by Monday (`₹11.35 Cr`) and Friday (`₹11.18 Cr`).

---

## 7. Predictive Analytics & Forecasting Methodology

### 7.1 Alignment with Presentation (`Predictive-Analytics-on-Mobile-Sales.pptx`)
The accompanying 10-slide presentation outlines a Linear Regression workflow (`80/20` train-test split, feature encoding, $R^2$ and MAE evaluation). In the original slide deck, illustrative hardware-spec placeholders (RAM, Storage, Battery) were used as conceptual examples; our Python implementation (`src/predictive_modeling.py`) implements the actual end-to-end ML pipeline directly on the real `Mobile Sales Data.xlsx` columns and expands it with non-linear ensembles and time-series forecasting.

### 7.2 Data Leakage Fix

The target `Total Revenue` is defined as `Units Sold × Price Per Unit`. Both inputs reveal the target directly; price bands and other revenue/price-derived fields can also encode it. Customer Ratings and `Is_Satisfied` are post-sale information. The audit found the target-defining inputs in the earlier transaction model and a random train/test split that did not simulate prediction of future sales.

The revised transaction model excludes units sold, unit price, revenue, price bands, AOV/revenue-derived values, ratings, and satisfaction indicators. It uses only pre-sale/transaction-context fields: `Customer Age`, `Month`, `Day_of_Week_Num`, `Is_Weekend`, `Quarter`, `Brand`, `Mobile Model`, `City`, and `Payment Method`. Numeric scaling and one-hot encoding (`handle_unknown="ignore"`) are fitted inside a sklearn pipeline on the training data only. The chronological split trains on the earliest 80% of dates and tests on the latest 20% (3,067 train / 768 test rows; train through `2024-02-29`, test from `2024-03-01`).

| Model | Test $R^2$ | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: |
| Dummy Baseline (Mean) | `-0.0002` | `₹119,385.97` | `₹145,023.86` |
| Linear Regression | `0.0045` | `₹118,019.20` | `₹144,685.34` |
| Ridge Regression | `0.0046` | `₹118,020.68` | `₹144,676.32` |
| Gradient Boosting | `0.0035` | `₹118,286.95` | `₹144,752.76` |
| **Random Forest (Best)** | **`0.0136`** | **`₹118,007.08`** | **`₹144,020.27`** |

These are the measured holdout results; the weak R² is retained and reported without tuning toward the former leakage-driven scores.

### 7.3 Monthly Revenue Time-Series Forecasting
- **Training Window**: `35` complete calendar months (`2021-11` to `2024-09`). Partial boundary months (`2021-10` and `2024-10`) are excluded from training to prevent artificial boundary dips.
- **Features**: Linear trend index (`t_idx`), cyclical month encoding (`sin_month`, `cos_month`), and autoregressive lags (`lag_1`, `lag_2`, `rolling_3`).
- **Model & Backtest**: `StandardScaler + Ridge(alpha=5.0)` is fitted on months before the final six-month holdout. Backtest predictions are recursive, so later holdout months use earlier predictions rather than held-out actual revenue as lag inputs. The measured backtest is **R² = `-0.74`**, **MAE = `₹1,257,346.05`**, **RMSE = `₹1,426,970.73`**, and **MAPE = `6.29%`**.
- **6-Month Forward Forecast (`outputs/reports/monthly_forecast.csv`)**:

| Month | Forecasted Revenue (INR) | 95% Lower Bound (INR) | 95% Upper Bound (INR) |
| --- | ---: | ---: | ---: |
| `2024-10` *(full-month projection)* | ₹21,150,475.10 | ₹18,353,612.47 | ₹23,947,337.73 |
| `2024-11` | ₹20,054,092.27 | ₹17,257,229.64 | ₹22,850,954.89 |
| `2024-12` | ₹20,408,364.83 | ₹17,611,502.20 | ₹23,205,227.46 |
| `2025-01` | ₹20,421,072.98 | ₹17,624,210.35 | ₹23,217,935.61 |
| `2025-02` | ₹20,738,629.30 | ₹17,941,766.67 | ₹23,535,491.93 |
| `2025-03` | ₹20,858,330.03 | ₹18,061,467.41 | ₹23,655,192.66 |

### 7.4 Limitations

The dataset appears synthetic: transactions average about five units and prices are evenly spread, which may leave little predictive signal in brand, city, or calendar fields. The monthly forecast uses only 35 complete months, so its backtest and projections should be interpreted cautiously.

---

## 8. Setup, Execution & Testing Guide

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell/CMD

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the entire pipeline (cleaning + EDA + charts + modeling + forecast)
python -m src.run_pipeline

# 4. Run individual stages if needed
python -m src.data_cleaning
python -m src.eda_analysis
python -m src.predictive_modeling

# 5. Run automated tests
pytest -v
```

---

## 9. GitHub Publishing Checklist

Before pushing to GitHub:
1. Initialize Git (if not already initialized):
   ```bash
   git init
   git branch -M main
   git add .
   git status   # Confirm .venv/ and temporary files are ignored by .gitignore
   git commit -m "Complete Mobile Sales analytics pipeline, charts, tests, and documentation"
   ```
2. Add your remote repository and push:
   ```bash
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```
3. Note on file sizes: `Predictive-Analytics-on-Mobile-Sales.pptx` (~11.4 MB) is well under GitHub's 100 MB single-file limit, and large `.joblib` model binaries are excluded by `.gitignore` (regenerated locally via `python -m src.run_pipeline`). No Git LFS configuration is required.

---

## 10. Future Enhancements

- Build an interactive **Streamlit** or **FastAPI** web app consuming `outputs/models/revenue_predictor.joblib` for live what-if revenue simulations.
- Add **GitHub Actions CI** (`.github/workflows/ci.yml`) to run `pytest` automatically on every push and pull request.
- Connect Power BI directly to `data/cleaned_mobile_sales.csv` so dashboard slicers reflect the standardized `Day Name` values and engineered `Price_Segment` / `Age_Group` columns.
