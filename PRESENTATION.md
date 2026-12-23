# KiranaSathi — Presentation Slides Outline

**Subject:** Machine Learning  
**University:** Shoolini University  
**Students:** Vanshika (Roll No. GF202455061), Kripansh (Roll No. GF202455645)  
**Faculty:** Maya Thapa  
**Format:** 14 slides (suggested 12–15 minutes + Q&A)

---

## Slide 1: Title Slide
- **Title:** KiranaSathi — Store & Grocery Family Demand Forecasting Assistant
- **Subject:** Machine Learning Project
- **University:** Shoolini University
- **Presented by:** Vanshika (GF202455061), Kripansh (GF202455645)
- **Faculty:** Maya Thapa
- **GitHub Repository:** `[INSERT GITHUB REPOSITORY URL]`

---

## Slide 2: Problem Statement
- Small neighborhood grocery (kirana) stores operate on thin margins and limited storage.
- **Overstocking** blocks working capital and risks spoilage (dairy, produce, bakery).
- **Understocking** causes lost sales and customer churn.
- **Supplier lead times** complicate knowing *when* and *how much* to reorder.
- **Goal:** Build a data-driven ML assistant that forecasts daily and weekly demand and converts forecasts into clear reorder recommendations.

---

## Slide 3: Objectives
1. Filter and aggregate retail transaction data into a clean **Store × Grocery Product Family** daily and weekly history.
2. Engineer leakage-free temporal, lag, and rolling demand features.
3. Train and compare Linear Regression, Decision Tree, and Random Forest models against naive/rolling baselines using chronological validation.
4. Implement **recursive multi-step forecasting** for supplier lead-time demand.
5. Deploy a local **Streamlit web application** with inventory alerts, reorder calculations, and analytics visualizations.

---

## Slide 4: Dataset Overview
- **Source:** Corporación Favorita Grocery Sales (`data/favorita_train.csv`, 121.8 MB)
- **Raw dataset:** 3,000,888 rows | 54 stores | 33 product families | `2013-01-01` to `2017-08-15`
- **Columns:** `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion` (0 missing values in inspected columns)
- **Grocery filtering:** 16 kirana-relevant product families mapped into 8 broader categories
- **Aggregated daily grid:** 1,454,976 rows (87.65% positive-sale days; 12.35% zero-sale days)
- **Aggregated weekly grid:** 208,224 complete weeks (≥ 6 days/week, Monday-start)

---

## Slide 5: Feature Engineering & Leakage Prevention
- **Daily model (19 features):**
  - Identifiers: `store_nbr`, `Sub_Category_encoded`, `Category_encoded`
  - Calendar: `Year`, `Month`, `Day`, `DayOfWeek`, `WeekOfYear`, `Quarter`, `IsWeekend`, `IsMonthEnd`
  - Lags: `Qty_Lag_1`, `Qty_Lag_7`, `Qty_Lag_14`, `Qty_Lag_28`
  - Rolling (`shift(1)`): 7-day & 28-day Mean and Std
- **Weekly model (13 features):**
  - Identifiers, `Year`, `Month`, `Quarter`, `WeekOfYear`, `Weekly_Lag_1/2/4/8`, `Weekly_Rolling_4_Mean`, `Weekly_Rolling_8_Mean`
- **Leakage prevention:**
  - Global chronological 80/20 split (no random shuffling)
  - Warm-up exclusion (first 28 days / 8 weeks per store-family series)
  - Strict `shift(1)` before rolling windows

---

## Slide 6: System Architecture
```text
data/favorita_train.csv (3.0M rows)
        │
        ▼
src/train_models.py (filter 16 families → aggregate → features → 80/20 split → train & evaluate)
        │
        ▼
models/ (10 saved artifacts: daily & weekly RF models, encoders, mappings, daily_history.parquet, train_stats.pkl)
        │
        ▼
src/forecasting.py (recursive daily/weekly forecast + reorder calculation helpers)
        │
        ▼
streamlit_app/app.py (Forecast & Reorder | Analytics Dashboard | About)
```

---

## Slide 7: Daily Model Evaluation
- **Chronological Test Set:** `2016-09-17` to `2017-08-15` (286,848 rows; 1,143,936 training rows after warmup)

| Model | Test MAE | Test RMSE | Test R² | Fit Time |
|---|---:|---:|---:|---:|
| Baseline: 7-Day Rolling Mean | 231.843 | 652.301 | 0.8741 | — |
| Baseline: 7-Day Seasonal Naive (`Lag-7`) | 195.263 | 648.590 | 0.8755 | — |
| Linear Regression | 166.168 | 508.704 | 0.9234 | 1.18 s |
| Decision Tree | 152.294 | 502.980 | 0.9251 | 11.79 s |
| **Random Forest (Selected)** | **134.597** | **455.641** | **0.9386** | 134.14 s |

- Selected Random Forest improves over the 7-day naive baseline by **60.666 MAE (31.1%)**.

---

## Slide 8: Weekly Model Evaluation
- **Aggregated weekly dataset:** 208,224 complete weeks

| Model | Test MAE | Test RMSE | Test R² | Fit Time |
|---|---:|---:|---:|---:|
| Baseline: 1-Week Naive (`Lag-1`) | 795.449 | 2,369.390 | 0.9619 | — |
| Baseline: 4-Week Rolling Mean | 709.073 | 2,049.702 | 0.9715 | — |
| Decision Tree | 760.793 | 2,313.492 | 0.9637 | 1.04 s |
| Linear Regression | 743.787 | 2,092.789 | 0.9703 | 0.07 s |
| **Random Forest (Selected)** | **669.348** | **1,998.546** | **0.9729** | 9.25 s |

- Selected Random Forest outperforms both weekly baselines (**126.101 MAE** better than Lag-1; **39.725 MAE** better than Roll-4).

---

## Slide 9: Recursive Forecasting & Reorder Logic
- **Recursive Multi-Step Forecasting:** Each predicted day (or week) is appended to the history window before computing lag and rolling features for the next step.
- **Inventory Formulas (`src/forecasting.py`):**
  - `Lead-Time Demand (LTD) = sum(horizon_forecasts)`
  - `Safety Stock = LTD × (safety_factor − 1)`
  - `Reorder Point (ROP) = LTD + Safety Stock`
  - `Suggested Order = ceil(max(0, ROP − Current Stock))`
  - `Days of Stock = Current Stock / Avg Daily Demand`
- **Stock Alerts:** Critical (≤ 3 days), Warning (≤ 7 days), Healthy (> 7 days)

---

## Slide 10: Live Application Features (Streamlit)
1. **Demand Forecast & Reorder:** Daily (1–30 days) and Weekly (1–52 weeks) forecasts; Store ID & Family selection; ML vs Statistical Mean toggle; breakdown table; Plotly bar chart.
2. **Analytics Dashboard:** Store/category/family/date filters; KPIs; Monthly & Day-of-Week Trends; Top-N Product Families & Category Pie; Calendar seasonality & zero-sale rate; Family Detail series; Z-score Anomaly Detection (`|Z| > 2`).
   - *Note:* Profit Intelligence tab displays a fallback notice because `favorita_train.csv` lacks monetary `Sales`/`Profit`/`Discount` columns.
3. **About Page:** Dynamic metrics, comparison tables, methodology, and limitations loaded directly from `models/train_stats.pkl`.

---

## Slide 11: Verified Example Output (Artifact Test)
- Sample 7-day forecast starting `2016-09-17` (from `test_artifacts.py`, stock = 100, safety factor = 1.2):
  - **Store #1 | DAIRY | LT=7d:** LTD = `4,318.2` | ROP = `5,181.9` | Suggested Order = `5,082` units
  - **Store #44 | DAIRY | LT=7d:** LTD = `16,955.6` | ROP = `20,346.7` | Suggested Order = `20,247` units
  - **Store #1 | GROCERY I | LT=7d:** LTD = `16,022.7` | ROP = `19,227.3` | Suggested Order = `19,128` units
- Demonstrates strong **store-specific** and **product-family-specific** differentiation.

---

## Slide 12: Limitations
- External retail benchmark dataset (Ecuador) rather than primary Indian kirana logs.
- Product-family granularity (not individual SKU barcodes).
- `onpromotion` and external holiday/economic data not yet included as model features.
- Zero-sale days treated as zero demand (includes closures/pre-opening periods).
- Configurable heuristic safety factor (not a statistical service-level guarantee).
- Profit/margin analytics inactive due to absent monetary columns in `train.csv`.
- Recursive forecasting can accumulate errors over longer horizons.

---

## Slide 13: Future Scope
- Fine-tune on primary Indian kirana transaction data.
- Add `onpromotion`, holiday, and seasonal festival indicators.
- Introduce quantile/interval forecasting for probabilistic safety stock.
- Add SKU-level forecasting and perishable expiry/wastage awareness.
- Deploy to cloud hosting and add Hindi/regional language UI support.

---

## Slide 14: Conclusion & Demo
- KiranaSathi delivers a verified, leakage-free daily (**R² = 0.9386**) and weekly (**R² = 0.9729**) demand forecasting system with actionable reorder recommendations in a local Streamlit interface.
- **Run locally:** `streamlit run streamlit_app/app.py`
- **GitHub:** `[INSERT GITHUB REPOSITORY URL]`
- *Insert live app screenshots here during final slide deck preparation.*
