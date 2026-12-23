# KiranaSathi — Store & Grocery Family Demand Forecasting Assistant

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange.svg)

**KiranaSathi** is a machine-learning-based demand forecasting and inventory reorder assistant designed for small retail / kirana stores. It forecasts **daily and weekly demand** at the **Store × Grocery Product Family** level using the **Corporación Favorita** dataset and converts those forecasts into whole-unit reorder recommendations considering supplier lead time and a configurable safety stock factor.

> **Academic Project** — Machine Learning | Shoolini University  
> **Students:** Vanshika (Roll No. GF202455061), Kripansh (Roll No. GF202455645)  
> **Faculty:** Maya Thapa  
> **Repository URL:** Not yet published (local Git branch `main`; push after creating a GitHub repo)

---

## Problem Statement

Small Indian kirana stores manage hundreds of fast-moving and perishable goods under tight margins and limited storage space. Without data-driven planning:
- **Overstocking** locks up working capital and increases spoilage risk.
- **Understocking** leads to lost sales and dissatisfied customers.
- **Supplier lead times** make it difficult to estimate how much stock is needed before the next delivery arrives.

KiranaSathi demonstrates an end-to-end machine learning workflow that transforms historical store-level sales data into actionable daily/weekly demand forecasts and reorder quantities.

---

## Dataset Summary

- **Dataset:** Corporación Favorita Grocery Sales Forecasting (`data/favorita_train.csv`, 121.8 MB — excluded from Git tracking via `.gitignore`)
- **Raw dataset size:** 3,000,888 rows across 54 stores and 33 product families (`2013-01-01` to `2017-08-15`)
- **Raw columns:** `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion` (no missing values in inspected columns)
- **Filtered Kirana-relevant scope:** 16 grocery product families mapped into 8 broader categories across all 54 stores
- **Aggregated daily grid:** **1,454,976 rows** (`1,275,336` positive-sale store-family-days = **87.65%**, `179,640` zero-sale rows = **12.35%**)
- **Aggregated weekly grid (≥ 6 days/week):** **208,224 rows** (Monday-start weeks)

See [DATASET_DOWNLOAD_INSTRUCTIONS.md](DATASET_DOWNLOAD_INSTRUCTIONS.md) for instructions on obtaining and placing `data/favorita_train.csv`.

### Active Grocery Product Families (16) & Mapped Categories (8)

| Category | Included Product Families |
|---|---|
| Bakery & Bread | `BREAD/BAKERY` |
| Beverages | `BEVERAGES` |
| Dairy & Eggs | `DAIRY`, `EGGS` |
| Fresh Produce | `PRODUCE` |
| Frozen & Prepared Foods | `FROZEN FOODS`, `PREPARED FOODS` |
| Household & Personal Care | `CLEANING`, `HOME CARE`, `PERSONAL CARE` |
| Meat, Poultry & Seafood | `MEATS`, `POULTRY`, `SEAFOOD` |
| Staples & Packaged Groceries | `DELI`, `GROCERY I`, `GROCERY II` |

---

## Verified Model Performance

All models were trained in [src/train_models.py](src/train_models.py) using a **strict global chronological 80/20 split** (no random shuffling), with warm-up exclusion per store-family series (first 28 days for daily models; first 8 weeks for weekly models) and lag/rolling features computed strictly from past observations (`shift(1)` before rolling).

**Model selection note:** In `src/train_models.py`, candidate models are compared and the winning model is selected using MAE on the chronological 80/20 holdout split itself (no separate untouched final test set is held out after model selection). Reported metrics therefore represent **chronological holdout / model-selection performance**.

### Daily Demand Forecasting (`2016-09-17` to `2017-08-15`, 286,848 holdout rows; 1,143,936 training rows after warmup)

| Model | Features | Test MAE | Test RMSE | Test R² | Fit Time |
|---|---:|---:|---:|---:|---:|
| Baseline: 4-Week / 7-Day Rolling Mean | — | 231.843 | 652.301 | 0.8741 | — |
| Baseline: 7-Day Seasonal Naive (`Qty_Lag_7`) | — | 195.263 | 648.590 | 0.8755 | — |
| Linear Regression | 19 | 166.168 | 508.704 | 0.9234 | 1.18 s |
| Decision Tree (`max_depth=12, min_samples_leaf=20`) | 19 | 152.294 | 502.980 | 0.9251 | 11.79 s |
| **Random Forest (`n_estimators=50, max_depth=14, min_samples_leaf=20`)** ✅ | **19** | **134.597** | **455.641** | **0.9386** | 134.14 s |

Selected daily model beats the 7-day seasonal naive baseline by **60.666 MAE** (**31.1% reduction**).

### Weekly Demand Forecasting (`2016-09-19` to `2017-08-07`, 40,608 holdout rows; 160,704 training rows after 8-week warmup from 208,224 aggregated weeks)

| Model | Features | Test MAE | Test RMSE | Test R² | Fit Time |
|---|---:|---:|---:|---:|---:|
| Baseline: 1-Week Naive (`Weekly_Lag_1`) | — | 795.449 | 2,369.390 | 0.9619 | — |
| Baseline: 4-Week Rolling Mean | — | 709.073 | 2,049.702 | 0.9715 | — |
| Decision Tree (`max_depth=12, min_samples_leaf=10`) | 13 | 760.793 | 2,313.492 | 0.9637 | 1.04 s |
| Linear Regression | 13 | 743.787 | 2,092.789 | 0.9703 | 0.07 s |
| **Random Forest (`n_estimators=50, max_depth=14, min_samples_leaf=10`)** ✅ | **13** | **669.348** | **1,998.546** | **0.9729** | 9.25 s |

Selected weekly model beats both the 1-week naive baseline (**126.101 MAE reduction**) and the 4-week rolling mean baseline (**39.725 MAE reduction**).

---

## Verified Application Features

The Streamlit application ([streamlit_app/app.py](streamlit_app/app.py)) includes three pages:

1. **Demand Forecast & Reorder**
   - Toggle between **Daily Forecasting** (1–30 day lead time) and **Weekly Forecasting** (1–52 week lead time)
   - Select **Store ID** (54 stores), **Product Family** (16 grocery families), forecast start date, current combined stock, lead time, and safety stock factor (`1.0` to `2.0`)
   - Switch between **ML Model (Random Forest — Recommended)** and **Statistical Mean (Store-Family Baseline)**
   - Performs recursive multi-step forecasting so each step's prediction feeds subsequent lag/rolling features
   - Displays reorder point, safety stock, whole-unit suggested order quantity (`ceil(max(0, ROP − Current Stock))`), days of stock remaining, stock alert status (**Critical ≤ 3 days**, **Warning ≤ 7 days**, **Healthy > 7 days**), formula breakdown table, and Plotly bar chart comparison
2. **Analytics Dashboard** (powered by `models/daily_history.parquet`)
   - Filters by Store ID, Category, Product Family, and Date Range
   - Summary KPIs: Total Quantity, Avg Daily Quantity, Days with Sales, Zero-Sale Days
   - Tabs: **Trends** (monthly line + day-of-week bar), **Product Families** (top-N horizontal bar + category pie), **Calendar** (monthly seasonality + zero-sale rate), **Detail** (single-family time series + stats), **Anomaly Detection** (Z-score with `|Z| > 2`)
   - *Note on Profit Intelligence tab:* The tab exists in the UI, but is **not** a functioning profit-analysis system on the current dataset because Corporación Favorita `train.csv` lacks monetary `Sales`, `Profit`, and `Discount` columns; it displays an informational fallback notice only.
3. **About**
   - Displays dataset overview, engineered features, chronological validation setup, daily/weekly model comparison tables, limitations, and project structure.

---

## Project Structure

```text
KiranaSathi/
├── data/
│   └── favorita_train.csv               # Raw dataset (121.8 MB; excluded from Git)
├── models/                              # Active trained artifacts (~21.5 MB total)
│   ├── best_model.pkl                   # Daily RandomForestRegressor
│   ├── weekly_demand_model.pkl          # Weekly RandomForestRegressor
│   ├── feature_columns.pkl              # 19 daily feature names
│   ├── weekly_feature_columns.pkl       # 13 weekly feature names
│   ├── label_encoders.pkl               # LabelEncoders for family & category
│   ├── scaler.pkl                       # StandardScaler fitted on daily train split
│   ├── category_mapping.csv             # 8 category mappings
│   ├── subcat_mapping.csv               # 16 product family mappings
│   ├── daily_history.parquet            # 1,454,976 aggregated daily history rows
│   └── train_stats.pkl                  # Verified metrics & split metadata
├── src/
│   ├── forecasting.py                   # Shared feature, recursive forecast & reorder helpers
│   └── train_models.py                  # Reproducible daily & weekly training pipeline
├── streamlit_app/
│   └── app.py                           # Streamlit web application
├── reports/
│   ├── KiranaSathi_Project_Report.pdf   # Final formatted academic report (PDF)
│   └── KiranaSathi_Project_Report.docx  # Editable academic report (DOCX)
├── requirements.txt                     # Python dependencies (includes pyarrow)
├── test_artifacts.py                    # Daily model & reorder verification script
├── test_weekly.py                       # Weekly model & reorder verification script
├── verify_stats.py                      # Prints verified metrics from train_stats.pkl
├── DATASET_DOWNLOAD_INSTRUCTIONS.md     # Dataset download & placement guide
├── PROJECT_REPORT.md                    # Markdown source of the project report
├── PRESENTATION.md                      # Slide outline for project presentation
├── VIVA_QUESTIONS.md                    # Legacy viva Q&A notes (needs update)
└── .gitignore                           # Excludes raw CSV, caches, secrets, IDE clutter
```

---

## Installation & Setup

### Prerequisites
- Python **3.10+** (verified on Python **3.13.2**)
- `pip`

### 1. Clone the repository & install dependencies
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd KiranaSathi
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Optional: Place the raw dataset (only needed to retrain models)
Running the Streamlit app and verification scripts only requires the pre-trained artifacts inside `models/`. If you want to retrain from scratch, follow [DATASET_DOWNLOAD_INSTRUCTIONS.md](DATASET_DOWNLOAD_INSTRUCTIONS.md) to place `favorita_train.csv` inside `data/`.

### 3. Verify pre-trained artifacts
```bash
python test_artifacts.py
python test_weekly.py
python verify_stats.py
```

### 4. Launch the Streamlit application
```bash
streamlit run streamlit_app/app.py
```
Open `http://localhost:8501` in your browser.

### 5. Optional: Retrain models from scratch
```bash
python src/train_models.py
```
*(Overwrites artifacts in `models/` — not required to run the application.)*

---

## Tech Stack

| Layer | Libraries / Tools |
|---|---|
| Language | Python 3.10+ (tested on 3.13.2) |
| Data Processing | Pandas, NumPy, PyArrow (Parquet I/O) |
| Machine Learning | Scikit-learn (`RandomForestRegressor`, `DecisionTreeRegressor`, `LinearRegression`, `LabelEncoder`, `StandardScaler`) |
| Visualization | Plotly (interactive app charts), Matplotlib & Seaborn |
| Web Interface | Streamlit |
| Model Persistence | Joblib |

---

## Limitations

- **External benchmark dataset:** Uses Corporación Favorita retail data (Ecuador) rather than primary transaction logs from an Indian kirana shop.
- **Aggregate granularity:** Forecasts at the **Store × Product Family** level rather than individual SKU barcodes.
- **No monetary/profit columns:** Profit margin and discount analytics are unavailable on `favorita_train.csv`; the `onpromotion` column is not used in the current model feature set.
- **Zero-sale interpretation:** Days with zero recorded sales are treated as zero demand (including closures or pre-opening periods).
- **Heuristic safety factor:** The safety factor (`1.0`–`2.0`) is a user-configurable multiplier, not a statistically derived service-level guarantee.
- **Recursive forecast drift:** Multi-step recursive predictions reuse prior predictions as lags, so errors can accumulate over long horizons.
- **No deployment or live integrations:** Runs locally via Streamlit; no live POS, expiry tracking, or supplier API integration is implemented.

---

## Verification Status

Verified in this workspace on Python 3.13.2 (`streamlit==1.67.0`, `pandas==3.0.2`, `scikit-learn==1.8.0`, `pyarrow==26.0.1`):
- `python test_artifacts.py` — passed (exit code 0)
- `python test_weekly.py` — passed (exit code 0)
- `python verify_stats.py` — passed (exit code 0)
- `streamlit run streamlit_app/app.py` — HTTP 200 on `/_stcore/health` (`ok`) and `/`
- Automated `AppTest` smoke run across Daily ML, Daily Statistical Mean, Weekly ML, Analytics Dashboard (all 6 tabs), and About page — 0 exceptions, 0 errors

---

## Future Scope

- Collect real transaction logs from Indian kirana stores to evaluate domain transfer.
- Incorporate exogenous features such as `onpromotion`, holidays, oil prices, and local festivals.
- Add prediction intervals (e.g., quantile regression forests) for statistically grounded safety stock.
- Support SKU-level forecasting and perishable expiry/wastage modeling.
- Add multilingual UI (Hindi / regional languages) and cloud deployment.

---

## License

`[SPECIFY LICENSE, e.g., MIT License]` — Developed for academic submission at Shoolini University.
