# KiranaSathi: Store and Grocery Family Demand Forecasting & Inventory Reorder Assistant

---

## 1. Title Page

**Project Title:** KiranaSathi — Store and Grocery Family Demand Forecasting & Inventory Reorder Assistant  
**Subject:** Machine Learning  
**University:** Shoolini University  
**Department:** `[DEPARTMENT — TO BE FILLED]`  
**Academic Session:** `[ACADEMIC SESSION — TO BE FILLED]`  

**Submitted By:**
- **Vanshika** — Roll No. `GF202455061`
- **Kripansh** — Roll No. `GF202455645`

**Under the Guidance of:**  
- **Maya Thapa** (Faculty)

**GitHub Repository:** Not yet published (local Git repository on branch `main`; no remote configured)  
**Live Application URL:** Not yet deployed (verified locally at `http://localhost:8501`)

---

## 2. Abstract

Small neighborhood grocery stores (*kirana* stores) face persistent inventory planning challenges because they operate with thin margins, constrained shelf space, perishable goods, and uncertain supplier lead times. Overstocking ties up working capital and increases spoilage, whereas understocking leads to lost sales and reduced customer trust. **KiranaSathi** is a machine-learning-based demand forecasting and inventory reorder assistant designed to demonstrate how historical sales records can be transformed into actionable replenishment recommendations.

The system uses the **Corporación Favorita Grocery Sales Forecasting** dataset (`data/favorita_train.csv`, 3,000,888 raw rows spanning `2013-01-01` to `2017-08-15`), filtered to **16 grocery product families** across **54 stores** and mapped into **8 broader categories**. After aggregation, the daily modeling grid contains **1,454,976 rows**, and the complete Monday-start weekly grid contains **208,224 rows**. Lag and rolling features are computed strictly from past observations (`shift(1)` prior to rolling) and evaluated using a **global chronological 80/20 split** with warm-up exclusion (28 days for daily models, 8 weeks for weekly models) to prevent temporal data leakage.

Three supervised regression models — Linear Regression, Decision Tree, and Random Forest — were compared against naive and rolling baselines on a chronological 80/20 holdout split (used for both model selection by lowest MAE and metric reporting; no separate untouched final test set was reserved). The selected **daily Random Forest** model (19 features) achieved **MAE = 134.597**, **RMSE = 455.641**, and **R² = 0.9386** on the chronological holdout split (`2016-09-17` to `2017-08-15`, 286,848 rows), outperforming the 7-day seasonal naive baseline (**MAE = 195.263**, **R² = 0.8755**) by **31.1% in MAE**. The selected **weekly Random Forest** model (13 features) achieved **MAE = 669.348**, **RMSE = 1,998.546**, and **R² = 0.9729** on the weekly holdout split (`2016-09-19` to `2017-08-07`, 40,608 rows), beating both the 1-week naive baseline (**MAE = 795.449**) and the 4-week rolling mean baseline (**MAE = 709.073**). Both models run locally inside an interactive **Streamlit** application featuring recursive multi-step lead-time forecasting, whole-unit reorder calculations, stock alert indicators, and an interactive analytics dashboard.

---

## 3. Introduction

Neighborhood grocery (*kirana*) stores play a central role in everyday household retail across India. Despite high transaction frequency and diverse product assortments (staples, beverages, dairy, fresh produce, household care, and packaged goods), many small stores rely on informal memory, visual shelf checks, or intuition when deciding how much inventory to order.

Applying machine learning to retail demand forecasting allows historical sales patterns — such as recent momentum, day-of-week peaks, and product-family demand scale — to inform replenishment decisions. However, raw demand predictions alone are insufficient for day-to-day store operations; a practical assistant must also translate forecasts over a supplier lead time into clear, whole-unit order quantities and stock status alerts.

**KiranaSathi** bridges this gap by combining:
1. A reproducible, leakage-free **training and evaluation pipeline** (`src/train_models.py`) for daily and weekly forecasting;
2. Shared **recursive multi-step forecasting and inventory reorder helpers** (`src/forecasting.py`); and
3. A local **Streamlit web application** (`streamlit_app/app.py`) providing forecasting, reorder breakdown, and exploratory demand analytics.

---

## 4. Problem Statement

Given historical daily sales records organized by store and product family, build a machine-learning system that:
1. Accurately forecasts **daily** and **weekly** unit demand per **Store × Grocery Product Family** without using future information (data leakage);
2. Beats transparent statistical baselines (seasonal naive and rolling average forecasts) on a strictly chronological held-out test set;
3. Computes multi-step **lead-time demand** recursively over a configurable supplier delivery window; and
4. Converts demand forecasts, current combined stock, lead time, and a configurable safety stock factor into actionable **reorder points**, **whole-unit suggested order quantities**, **days of stock remaining**, and **alert levels**.

---

## 5. Objectives

The specific objectives of this project are:
1. **Data curation & aggregation:** Filter raw retail sales records to kirana-relevant grocery families and construct clean daily and weekly historical grids.
2. **Leakage-free feature engineering:** Derive store/product identifiers, calendar attributes, lag features, and past-only rolling statistics.
3. **Model comparison & validation:** Train and compare Linear Regression, Decision Tree, and Random Forest regressors against naive and rolling baselines using MAE, RMSE, and R².
4. **Multi-step inventory planning:** Implement recursive daily and weekly forecasting and integrate lead-time demand, safety stock, reorder point, and whole-unit order sizing.
5. **Interactive application delivery:** Expose the trained models and historical analytics through a verified, easy-to-use Streamlit interface.
6. **Reproducibility & documentation:** Package code, verification scripts, pre-trained artifacts, dependency specifications, and accurate academic documentation suitable for review and GitHub submission.

---

## 6. Dataset Description and Preprocessing

### 6.1 Source and Raw Dataset Characteristics

KiranaSathi uses the training split (`train.csv`, stored locally as `data/favorita_train.csv`, excluded from Git due to its 121.8 MB size) from Kaggle's **Store Sales - Time Series Forecasting** competition hosted by **Corporación Favorita** (Ecuador): https://www.kaggle.com/competitions/store-sales-time-series-forecasting

| Property | Verified Value |
|---|---|
| Local file path | `data/favorita_train.csv` |
| File size | 121,800,373 bytes (~116.2 MiB) |
| Total raw rows | 3,000,888 |
| Columns | `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion` |
| Date range | `2013-01-01` to `2017-08-15` |
| Unique stores | 54 (`store_nbr` 1–54) |
| Unique raw product families | 33 |
| Missing values in inspected columns | 0 |

### 6.2 Grocery Product Family Filtering & Category Mapping

Out of the 33 raw product families (which include non-grocery categories such as `AUTOMOTIVE`, `BOOKS`, `HARDWARE`, `LADIESWEAR`, `LAWN AND GARDEN`, and `PLAYERS AND ELECTRONICS`), **16 grocery and household families** relevant to a kirana store assortment are retained and mapped into **8 broader categories** inside `src/forecasting.py`:

| Mapped Category (`Category_encoded`) | Retained Product Families (`Sub_Category_encoded`) |
|---|---|
| Bakery & Bread (`0`) | `BREAD/BAKERY` (`1`) |
| Beverages (`1`) | `BEVERAGES` (`0`) |
| Dairy & Eggs (`2`) | `DAIRY` (`3`), `EGGS` (`5`) |
| Fresh Produce (`3`) | `PRODUCE` (`14`) |
| Frozen & Prepared Foods (`4`) | `FROZEN FOODS` (`6`), `PREPARED FOODS` (`13`) |
| Household & Personal Care (`5`) | `CLEANING` (`2`), `HOME CARE` (`9`), `PERSONAL CARE` (`11`) |
| Meat, Poultry & Seafood (`6`) | `MEATS` (`10`), `POULTRY` (`12`), `SEAFOOD` (`15`) |
| Staples & Packaged Groceries (`7`) | `DELI` (`4`), `GROCERY I` (`7`), `GROCERY II` (`8`) |

### 6.3 Aggregation & Exploratory Statistics

Sales are aggregated by `(store_nbr, family, date)` via summation to produce `models/daily_history.parquet`:
- **Aggregated daily rows:** `1,454,976` (54 stores × 16 families × 1,684 dates)
- **Positive-sale store-family-days:** `1,275,336` (**87.65%**)
- **Zero-sale store-family-days:** `179,640` (**12.35%**)
- **Total historical units sold:** `1,057,392,717.2` units (average `726.7` units per store-family-day)
- **Weekly aggregation (`build_weekly_history`):** Monday-start weeks retaining weeks with at least 6 observed days yield **208,224 rows**
- **Top 5 product families by total volume:** `GROCERY I` (343.5M), `BEVERAGES` (217.0M), `PRODUCE` (122.7M), `CLEANING` (97.5M), `DAIRY` (64.5M)
- **Lowest-volume families:** `PREPARED FOODS` (8.8M), `SEAFOOD` (2.0M), `GROCERY II` (2.0M)
- **Zero-sale rate range by family:** `8.06%` (`BREAD/BAKERY`) to `40.91%` (`HOME CARE`)
- **Day-of-week pattern:** Average store-family daily demand peaks on **Sunday (`946.2`)** and **Saturday (`874.7`)**, compared to **Thursday (`575.1`)**, **Tuesday (`650.9`)**, and **Friday (`657.3`)**.

### 6.4 Encoding & Scaling

- `LabelEncoder` encodes `Sub-Category` (0–15) and `Category` (0–7), saved in `models/label_encoders.pkl` and exported as `models/subcat_mapping.csv` and `models/category_mapping.csv`.
- A `StandardScaler` is fitted on the daily training matrix `X_train` and saved to `models/scaler.pkl` for artifact compatibility (note: tree-based models do not require feature scaling; raw unscaled features are passed to the saved Random Forest models at inference time).

---

## 7. System Architecture and Workflow

KiranaSathi follows a clean four-stage modular pipeline:

1. **Data Ingestion (`data/favorita_train.csv`):** Raw transaction-level store-family-date sales records.
2. **Training & Validation (`src/train_models.py`):** Filters to 16 grocery families, aggregates daily and weekly histories, engineers leakage-free features, performs global chronological 80/20 splits, compares baseline and ML models, selects the lowest-MAE model for each horizon, and writes 10 artifacts to `models/`.
3. **Shared Inference & Inventory Engine (`src/forecasting.py`):** Exposes reusable functions (`build_daily_feature_row`, `recursive_forecast`, `build_weekly_history`, `recursive_weekly_forecast`, and `calculate_inventory_metrics`) shared identically by training, tests, and the Streamlit app to prevent training–serving skew.
4. **Web Interface (`streamlit_app/app.py`):** Loads the pre-trained artifacts once via `@st.cache_resource` and serves forecasting, reorder recommendations, historical analytics, and methodology details.

```text
data/favorita_train.csv  (3,000,888 rows, 54 stores, 33 families)
          │
          ▼
src/train_models.py  (Filter 16 families → Aggregate → Features → 80/20 Split → Train & Evaluate)
          │
          ▼
models/  (best_model.pkl, weekly_demand_model.pkl, feature_columns.pkl, weekly_feature_columns.pkl,
          label_encoders.pkl, scaler.pkl, category_mapping.csv, subcat_mapping.csv,
          daily_history.parquet, train_stats.pkl)
          │
          ▼
src/forecasting.py  (Recursive daily/weekly forecast + inventory reorder metrics)
          │
          ▼
streamlit_app/app.py  (Page 1: Forecast & Reorder | Page 2: Analytics Dashboard | Page 3: About)
```

---

## 8. Machine Learning Algorithms and Methodology

### 8.1 Feature Engineering

**Daily Model Features (19 total):**
- *Identifiers (3):* `store_nbr`, `Sub_Category_encoded`, `Category_encoded`
- *Calendar (8):* `Year`, `Month`, `Day`, `DayOfWeek`, `WeekOfYear`, `Quarter`, `IsWeekend`, `IsMonthEnd` (`day >= 28`)
- *Lag Features (4):* `Qty_Lag_1`, `Qty_Lag_7`, `Qty_Lag_14`, `Qty_Lag_28` (per store-family series)
- *Past-Only Rolling Features (4):* `Qty_Rolling_7_Mean`, `Qty_Rolling_7_Std`, `Qty_Rolling_28_Mean`, `Qty_Rolling_28_Std` (computed after `shift(1)`)

**Weekly Model Features (13 total):**
- *Identifiers (3):* `store_nbr`, `Sub_Category_encoded`, `Category_encoded`
- *Calendar (4):* `Month`, `Quarter`, `WeekOfYear`, `Year`
- *Weekly Lags (4):* `Weekly_Lag_1`, `Weekly_Lag_2`, `Weekly_Lag_4`, `Weekly_Lag_8`
- *Past-Only Weekly Rolling Features (2):* `Weekly_Rolling_4_Mean`, `Weekly_Rolling_8_Mean` (computed after `shift(1)`)

### 8.2 Temporal Validation, Data Leakage Prevention & Model-Selection Disclosure

Because demand forecasting is a time-series problem, random K-fold shuffling would leak future demand into training. KiranaSathi prevents temporal leakage through:
1. **Global chronological 80/20 split:** All stores and families are split on the same cutoff date (`2016-09-17` for daily models; `2016-09-19` for weekly models). Daily training spans `2013-01-29` to `2016-09-16` (`1,143,936` rows after warmup) and holdout evaluation spans `2016-09-17` to `2017-08-15` (`286,848` rows). Weekly training spans `2013-02-25` to `2016-09-12` (`160,704` rows after warmup) and holdout evaluation spans `2016-09-19` to `2017-08-07` (`40,608` rows across 233 post-warmup unique weeks).
2. **Per-series warm-up exclusion:** The first 28 daily observations (8 weekly observations) per `(store_nbr, Sub-Category)` series are excluded from modeling so lag features are genuinely populated rather than zero-padded.
3. **Strict past-only rolling statistics:** Every rolling window operates on `grouped_qty.shift(1)` so the current target day/week never enters its own input features.
4. **Non-negative prediction clipping:** Regression outputs are clipped to `>= 0.0` during evaluation and recursive inference.

> **Important Methodological Disclosure (`src/train_models.py`):** In `compare_models(X_train, y_train, X_test, y_test)`, candidate models (Linear Regression, Decision Tree, and Random Forest) are trained on the chronological training split and **selected directly by lowest MAE on the same chronological holdout (`X_test, y_test`) split** whose metrics are reported below. There is **no separate untouched final test set** reserved after model selection; therefore, the reported scores represent **chronological holdout / model-selection performance** rather than a strictly independent final test evaluation. Additionally, `LabelEncoder` for `Sub-Category` and `Category` is fitted on the full filtered dataset before splitting (benign for a fixed, closed catalog of 16 families and 8 categories, disclosed here for completeness).

### 8.3 Candidate Models & Hyperparameters

For both daily and weekly horizons, three Scikit-learn regressors are trained and compared alongside simple statistical baselines:

| Algorithm | Daily Configuration | Weekly Configuration |
|---|---|---|
| Linear Regression | `LinearRegression()` (default OLS) | `LinearRegression()` (default OLS) |
| Decision Tree | `max_depth=12, min_samples_leaf=20, random_state=42` | `max_depth=12, min_samples_leaf=10, random_state=42` |
| Random Forest | `n_estimators=50, max_depth=14, min_samples_leaf=20, random_state=42` | `n_estimators=50, max_depth=14, min_samples_leaf=10, random_state=42` |

In both cases, the best model is selected strictly by **lowest test MAE**. After training, `n_jobs` is reset to `1` on the saved tree ensemble for predictable single-row Streamlit inference.

---

## 9. Daily and Weekly Forecasting Implementation

### 9.1 Recursive Multi-Step Forecasting

To estimate total demand over a supplier lead time $L$ (in days or weeks), KiranaSathi uses recursive one-step-ahead forecasting (`recursive_forecast` and `recursive_weekly_forecast` in `src/forecasting.py`):
1. Retrieve the historical demand sequence strictly prior to the requested forecast start date/week for the selected `(store_nbr, Sub-Category)`.
2. At step $t \in \{1, \dots, L\}$, build the feature row using the current calendar date/week and the tail of the history buffer (computing lags and rolling means/stds).
3. Predict $\hat{y}_t = \max(0, f(X_t))$.
4. Append $\hat{y}_t$ to the history buffer and advance the date by 1 day (or 1 week) before predicting step $t + 1$.
5. Sum all horizon predictions to obtain **Lead-Time Demand (LTD)**.

This captures day-of-week transitions and evolving momentum across the lead time instead of naively multiplying Day 1's prediction by $L$.

### 9.2 Inventory Reorder Calculation (`calculate_inventory_metrics`)

Given forecasted values $\{\hat{y}_1, \dots, \hat{y}_L\}$, current stock $S$, horizon length in days $D$ ($L$ for daily, $7L$ for weekly), and configurable safety factor $\alpha \in \{1.0, 1.1, 1.2, 1.3, 1.5, 2.0\}$:

- **Lead-Time Demand:** $\text{LTD} = \sum_{t=1}^{L} \max(0, \hat{y}_t)$
- **Safety Stock:** $\text{SS} = \text{LTD} \times \max(0, \alpha - 1)$
- **Reorder Point:** $\text{ROP} = \text{LTD} + \text{SS}$
- **Suggested Order (Whole Units):** $\text{Order} = \lceil \max(0, \text{ROP} - S) \rceil$
- **Average Daily Demand:** $\bar{d} = \text{LTD} / \max(D, 1)$
- **Days of Stock Remaining:** $S / \bar{d}$ (or `999.0` if $\bar{d} \le 10^{-6}$ and $S > 0$, `0.0` otherwise)

**Alert Thresholds:**
- **Critical (Red):** `days_of_stock <= 3`
- **Warning (Amber):** `3 < days_of_stock <= 7`
- **Healthy (Green):** `days_of_stock > 7`

The app also offers a **Statistical Mean (Store-Family Baseline)** toggle that assigns the constant historical store-family average across the horizon for transparent comparison against the Random Forest model.

---

## 10. Actual Application Features

All features below were inspected in `streamlit_app/app.py` and verified programmatically using `streamlit.testing.v1.AppTest` (0 exceptions, 0 errors):

1. **Sidebar Navigation & Model Summary**
   - Offline-safe styled KiranaSathi header banner (replacing a broken external placeholder URL discovered during audit).
   - Dynamic display of daily/weekly Random Forest metrics, baseline comparison, store count (54), product family count (16), and train/test date ranges loaded from `models/train_stats.pkl`.
   - Forecasting method selector: **ML Model (Random Forest — Recommended)** vs. **Statistical Mean (Store-Family Baseline)**.
2. **Page 1 — Demand Forecast & Reorder**
   - Toggle between **Daily Forecasting** (lead time 1–30 days) and **Weekly Forecasting** (lead time 1–52 weeks).
   - Store ID selector (`1`–`54`), Grocery Product Family selector (16 families, auto-populating Category and encoded ID), Forecast Date / Start Week picker, Current Combined Stock, Lead Time, and Safety Stock Factor slider.
   - Automatic clearing of stale session results whenever any input changes.
   - Outputs: 4 KPI cards, color-coded Stock Alert box, step-by-step recursive forecast table, formula breakdown table, and grouped Plotly bar chart comparing Current Stock, Reorder Point, and Suggested Order.
3. **Page 2 — Analytics Dashboard** (backed by `models/daily_history.parquet`)
   - Interactive filters: Store ID (`All` or specific store), Category, Product Family, and Date Range.
   - Summary KPIs: Total Quantity, Avg Daily Quantity, Days with Sales, and Zero-Sale Days (%).
   - **Trends tab:** Monthly total quantity line chart + average daily quantity by day of week bar chart.
   - **Product Families tab:** Top-N horizontal bar chart (slider 5–16) + category share pie chart.
   - **Calendar tab:** Average daily quantity by month + zero-sale rate by month.
   - **Detail tab:** Selected product family time series with avg/max/zero-day metrics.
   - **Anomaly Detection tab:** Per-family Z-score outlier flagging (`|Z| > 2`), displaying total anomalies (893 across the full unfiltered history: 817 high with `Z > 2`, 76 low with `Z < -2`).
   - **Profit Intelligence tab (inactive — not a functioning profit-analysis system on this dataset):** Although a *Profit Intelligence* tab appears in the Analytics Dashboard UI, it is **not** operational on the Corporación Favorita dataset because `train.csv` contains unit sales only and lacks monetary `Sales`, `Profit`, and `Discount` columns. Selecting it displays an informational fallback notice only.
4. **Page 3 — About**
   - Dynamically renders dataset overview, feature lists, chronological daily & weekly model comparison tables, validation methodology, limitations, and project structure.

---

## 11. Evaluation Metrics and Verified Results

### 11.1 Metric Definitions

Let $y_i$ denote actual demand, $\hat{y}_i$ denote non-negatively clipped predicted demand, and $N$ denote the number of test observations:

- **MAE (Mean Absolute Error):** $\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$ — average magnitude of error in original unit terms; less sensitive to extreme outliers.
- **RMSE (Root Mean Squared Error):** $\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$ — penalizes large forecast errors more heavily.
- **R² (Coefficient of Determination):** $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ — proportion of demand variance explained by the model.

### 11.2 Verified Daily Forecasting Results (Chronological Holdout / Selection Split)

Evaluated on `286,848` chronological holdout rows (`2016-09-17` to `2017-08-15`), trained on `1,143,936` rows after the 28-day warm-up exclusion (note: this same holdout split was used in `compare_models()` to select the winning model by lowest MAE):

| Model / Baseline | Features | Test MAE | Test RMSE | Test R² | Fit Time (s) |
|---|---:|---:|---:|---:|---:|
| Baseline: 7-Day Rolling Mean | — | 231.843 | 652.301 | 0.8741 | — |
| Baseline: 7-Day Seasonal Naive (`Qty_Lag_7`) | — | 195.263 | 648.590 | 0.8755 | — |
| Linear Regression | 19 | 166.168 | 508.704 | 0.9234 | 1.18 |
| Decision Tree Regressor | 19 | 152.294 | 502.980 | 0.9251 | 11.79 |
| **Random Forest Regressor (Selected)** | **19** | **134.597** | **455.641** | **0.9386** | **134.14** |

### 11.3 Verified Weekly Forecasting Results (Chronological Holdout / Selection Split)

Evaluated on `40,608` chronological holdout rows (`2016-09-19` to `2017-08-07`), trained on `160,704` rows (`2013-02-25` to `2016-09-12`) after the 8-week warm-up exclusion from `208,224` aggregated weeks (same holdout split used for model selection by lowest MAE):

| Model / Baseline | Features | Test MAE | Test RMSE | Test R² | Fit Time (s) |
|---|---:|---:|---:|---:|---:|
| Baseline: 1-Week Naive (`Weekly_Lag_1`) | — | 795.449 | 2,369.390 | 0.9619 | — |
| Baseline: 4-Week Rolling Mean | — | 709.073 | 2,049.702 | 0.9715 | — |
| Decision Tree Regressor | 13 | 760.793 | 2,313.492 | 0.9637 | 1.04 |
| Linear Regression | 13 | 743.787 | 2,092.789 | 0.9703 | 0.07 |
| **Random Forest Regressor (Selected)** | **13** | **669.348** | **1,998.546** | **0.9729** | **9.25** |

### 11.4 Verified Feature Importances (Gini Importance)

Extracted directly from the saved `models/best_model.pkl` and `models/weekly_demand_model.pkl` artifacts:

| Daily Random Forest (Top 6 of 19) | Importance | Weekly Random Forest (Top 6 of 13) | Importance |
|---|---:|---|---:|
| `Qty_Rolling_7_Mean` | 0.5255 | `Weekly_Lag_1` | 0.9566 |
| `Qty_Lag_7` | 0.3661 | `Weekly_Rolling_4_Mean` | 0.0180 |
| `Qty_Lag_14` | 0.0551 | `Weekly_Rolling_8_Mean` | 0.0110 |
| `Qty_Lag_1` | 0.0250 | `Weekly_Lag_4` | 0.0039 |
| `Qty_Lag_28` | 0.0088 | `WeekOfYear` | 0.0030 |
| `Day` | 0.0042 | `Weekly_Lag_8` | 0.0029 |

### 11.5 Verified Sample Recursive Forecast Outputs

Confirmed by executing `test_artifacts.py` and `test_weekly.py` (all passed with exit code `0`):

- **Daily (`start_date = 2016-09-17`, `stock = 100`, `safety_factor = 1.2`):**
  - Store #1 | `DAIRY` | LT=7d → LTD = `4,318.2`, ROP = `5,181.9`, Suggested Order = `5,082`
  - Store #44 | `DAIRY` | LT=7d → LTD = `16,955.6`, ROP = `20,346.7`, Suggested Order = `20,247`
  - Store #1 | `GROCERY I` | LT=7d → LTD = `16,022.7`, ROP = `19,227.3`, Suggested Order = `19,128`
- **Weekly (`stock = 500`, `safety_factor = 1.2`, 241 historical weeks):**
  - Store #1 | `DAIRY` | LT=4w → LTD = `18,067.0`, ROP = `21,680.4`, Suggested Order = `21,181`
  - Store #44 | `DAIRY` | LT=4w → LTD = `70,296.9`, ROP = `84,356.3`, Suggested Order = `83,857`

---

## 12. Results and Discussion

1. **Strong improvement over naive baselines:** On daily forecasting, the Random Forest reduces MAE from **195.263** (`Lag-7` baseline) to **134.597** — an improvement of **60.666 units per store-family-day (-31.1%)** — and improves R² from `0.8755` to `0.9386`. Weekly forecasting further reduces noise through aggregation, reaching **R² = 0.9729** and outperforming both weekly baselines.
2. **Dominance of short-term autocorrelation and weekly seasonality:** The top 5 daily features are all lag or rolling demand variables (`Qty_Rolling_7_Mean`, `Qty_Lag_7`, `Qty_Lag_14`, `Qty_Lag_1`, `Qty_Lag_28`), accounting for **98.05%** of total Gini importance. Similarly, `Weekly_Lag_1` contributes **95.66%** of weekly importance. This aligns with retail inventory theory: recent demand level and same-weekday patterns strongly govern near-term grocery sales.
3. **Why Random Forest outperformed Linear Regression and Decision Tree:** Random Forest captures nonlinear interactions between store scale, product family volume, day-of-week surges (notably Saturday/Sunday peaks of `874.7` and `946.2` units vs. Thursday's `575.1`), and recent lag histories while reducing the variance/overfitting observed in a single Decision Tree (especially visible in the weekly benchmark where the single Decision Tree scored `MAE = 760.793`, worse than Linear Regression's `743.787`, whereas Random Forest dropped to `669.348`).
4. **Store- and product-specific differentiation:** Automated tests verified that forecasts differ meaningfully between stores (e.g., Store #1 vs. Store #44 for `DAIRY`: `770.4` vs. `2,501.4` on Day 1) and between product families (e.g., `DAIRY` vs. `GROCERY I` at Store #1: `770.4` vs. `2,920.4`).

---

## 13. Limitations

- **No separate untouched test set:** Candidate model selection in `src/train_models.py` uses MAE on the same chronological holdout split (`X_test, y_test`) reported in Section 11; future work should reserve a three-way Train / Validation / Test split.
- **Benchmark dataset domain gap:** Corporación Favorita represents large supermarkets in Ecuador rather than small single-owner Indian kirana stores. Retraining on local Indian store logs is required before real-world commercial deployment.
- **Aggregate granularity:** Forecasts operate at the `Store × Product Family` level rather than individual SKU barcodes or pack sizes.
- **Unused exogenous signals:** Although `onpromotion` exists in the raw CSV, it is excluded from the current 19-feature daily and 13-feature weekly models; national holidays, local festivals, weather, and price changes are also not modeled.
- **Zero-sale ambiguity:** Zero recorded sales (`12.35%` overall; up to `40.91%` for `HOME CARE`) are treated as zero demand, although some zeros may reflect store closures, pre-opening periods, or stockouts.
- **Heuristic safety stock:** The safety factor (`1.0`–`2.0`) is a configurable multiplier rather than a statistically derived service-level formula using forecast error variance.
- **Profit Intelligence tab not functional on current data:** Monetary revenue, cost, profit, and discount fields are absent in `train.csv`, so this UI tab displays an informational fallback notice only.
- **Error accumulation in recursive forecasting:** Long lead times feed predicted values back as lags, which can compound prediction errors over extended horizons.
- **Local prototype only:** The application runs locally via Streamlit without user authentication, database persistence, live POS integration, or perishable expiry modeling.

---

## 14. Future Scope

1. **Primary Indian kirana dataset collection:** Validate and fine-tune models using real transaction records from local neighborhood grocery stores.
2. **Exogenous feature integration:** Incorporate `onpromotion`, Indian festival/holiday calendars, salary-day effects, and weather signals.
3. **Probabilistic forecasting:** Use quantile regression forests or conformal prediction intervals to derive statistically calibrated safety stock tied to target service levels.
4. **SKU-level & perishable modeling:** Extend forecasts to individual SKUs and incorporate shelf-life/expiry constraints for dairy, bakery, and produce.
5. **Production deployment & usability:** Containerize and deploy to cloud hosting, add CSV upload for custom store data, and support Hindi/regional language interfaces.
6. **Hyperparameter tuning & gradient boosting:** Benchmark LightGBM, XGBoost, or HistGradientBoostingRegressor alongside tuned Random Forest configurations using multi-fold time-series cross-validation.

---

## 15. Conclusion

**KiranaSathi** demonstrates a complete, reproducible, and leakage-free machine learning solution for store- and product-family-level grocery demand forecasting and inventory replenishment. Evaluated chronologically on the Corporación Favorita dataset across 54 stores and 16 grocery families, the selected Random Forest models achieved **R² = 0.9386 (MAE = 134.597)** on daily forecasting and **R² = 0.9729 (MAE = 669.348)** on weekly forecasting, clearly outperforming naive and rolling statistical baselines.

The project successfully translates statistical demand predictions into actionable operational decisions — recursive lead-time demand, safety stock, reorder point, whole-unit suggested order quantity, and stock alerts — inside a verified local Streamlit web application ready for academic evaluation and GitHub presentation.

---

## 16. References

1. **Corporación Favorita (2021).** *Store Sales - Time Series Forecasting*, Kaggle Competition. Available at https://www.kaggle.com/competitions/store-sales-time-series-forecasting (data files: https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data).
2. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5–32.
3. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
4. **McKinney, W. (2010).** *Data Structures for Statistical Computing in Python (pandas).* Proceedings of the 9th Python in Science Conference.
5. **Streamlit Documentation.** *Build and share data apps.* Available at https://docs.streamlit.io/
6. **Plotly Technologies Inc.** *Plotly Python Open Source Graphing Library.* Available at https://plotly.com/python/
7. **Hyndman, R. J., & Athanasopoulos, G. (2021).** *Forecasting: Principles and Practice* (3rd ed.). OTexts. Available at https://otexts.com/fpp3/

---

## 17. GitHub Repository & Application Links

- **GitHub Repository:** Not yet published. No remote GitHub repository is configured in this workspace; the cleaned project is committed locally on branch `main` with `.gitignore` excluding raw datasets, caches, secrets, IDE clutter, and backups. Pushing to GitHub requires the project owners' GitHub authentication.
- **Live Application URL:** Not yet deployed. Local execution was verified via Streamlit at `http://localhost:8501`. Cloud deployment on Streamlit Community Cloud requires first pushing the repository to GitHub and signing in to Streamlit Community Cloud.
