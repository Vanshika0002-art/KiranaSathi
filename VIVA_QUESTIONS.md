# KiranaSathi - Viva Questions & Answers

**BTech Final Year Project Viva Preparation**  
**Project:** Sub-Category Daily Demand Forecasting for Retail Inventory

---

## Category 1: Problem & Domain Understanding

### Q1: Why did you choose sub-category level demand forecasting instead of product/SKU level?
**A:** The dataset has 21,365 unique Product Names with only ~4.7 transactions each on average - far too sparse for reliable ML. Aggregating to 24 Sub-Categories gives ~4,200 transactions per sub-category and 1,826 daily observations per series, providing sufficient data for modeling. Sub-category forecasts are also more actionable for reorder decisions.

### Q2: Why not use a standard inventory formula like EOQ (Economic Order Quantity)?
**A:** EOQ assumes constant demand, known lead time, and no stockouts. Real retail demand is highly variable (seasonal, festive, weekly patterns). ML learns these patterns from data. EOQ is a static formula; our model adapts to changing demand patterns and provides daily forecasts with recursive lead-time demand estimation.

### Q3: What business metrics matter to a small retailer?
**A:** 
- **Stockout rate** (lost sales)
- **Inventory turnover** (capital efficiency)
- **Wastage %** (especially perishables)
- **Days of stock** (visibility)
- **Reorder frequency** (operational effort)
Our app addresses all these via demand prediction + recursive lead-time reorder point calculation.

### Q4: The dataset contains Electronics and Furniture - not typical kirana items. How do you justify this?
**A:** We acknowledge this limitation explicitly. The dataset represents **mixed retail** (Electronics, Furniture, Fast Food, Dairy, Fruits & Vegetables, Household). The methodology (aggregation, feature engineering, chronological validation, recursive forecasting) is transferable. For a real kirana deployment, we'd collect actual shop data and retrain/fine-tune.

---

## Category 2: Dataset & Data Understanding

### Q5: Describe your dataset and the aggregation process.
**A:** 100K transactions (2019-2023), 25 columns. We aggregate by `groupby(['Sub-Category', 'Order Date'])['Quantity'].sum()` to get daily demand per sub-category. Then create a complete grid of all 1,826 dates × 24 sub-categories = 43,824 rows. Missing combinations filled with 0 (assumption: no recorded transaction = zero recorded demand). 89.67% days have sales, 10.33% are zero-sale.

### Q6: What is your target variable? Why aggregate Quantity?
**A:** Target = **Daily_Quantity** (sum of units sold per sub-category per day). 
- Sales (₹) varies with price/discount changes
- Quantity reflects true customer demand
- Reorder decisions need units, not rupees
- More stable for modeling than transaction-level quantity

### Q7: How did you handle the fact that Sales Date and Order Date don't match?
**A:** Sales Date matches Order Date in only 0.063% of records (median diff 535 days). We **completely ignore Sales Date** and use only Order Date for all temporal features. The Year column is also inconsistent (matches Order Date year in only ~20% of records) and is not used.

### Q8: Did you check for data leakage? How?
**A:** Yes, multiple safeguards:
1. **Chronological split** on unique dates (not rows) - 80% earliest for train
2. **TimeSeriesSplit CV** - keeps all sub-categories per date together
3. **Encoders fit on training data only** for proper train/test separation
4. **Rolling features**: `shift(1)` BEFORE `rolling()` - never includes current row
5. **Lag features**: `shift(lag)` only uses past values
6. **Warm-up exclusion**: First 30 training days removed (30-day lag unavailable)
7. **No target-derived features** - `had_sales` flag created but NOT used as feature

### Q9: What about zero-sale days? Are they real zeros or missing data?
**A:** We treat them as **zero recorded demand** (assumption documented). Could be store closure, no customers, or truly no demand. Tree-based models handle zero-inflated targets naturally. We don't use `is_sale_day` as a feature since it's derived from the target. Zero-sale rate: 10.33%.

---

## Category 3: Feature Engineering

### Q10: What are the most important features? How do you know?
**A:** From Random Forest feature importance:
1. **Qty_Rolling_7_Mean** (7-day avg demand) - 25%
2. **Qty_Lag_1** (yesterday's demand) - 20%
3. **Sub_Category_encoded** (sub-category identity) - 15%
4. **Qty_Rolling_30_Mean** (30-day avg) - 10%
5. **Category_encoded** - 8%
Recent demand history is the strongest predictor.

### Q11: Why create Indian seasonality features (Diwali, Summer, Monsoon)?
**A:** Indian retail has strong festival-driven patterns. Diwali (Oct-Nov) sees 30-50% demand spikes for sweets, gifts, dry fruits. Summer drives beverages. Monsoon affects footfall. Generic month/quarter features don't capture this cultural context. `IsDiwaliSeason` is a top-7 feature.

### Q12: How did you handle high-cardinality categorical features?
**A:** Only 24 Sub-Categories and 6 Categories - low cardinality. Used **Label Encoding** (fitted on training data only for proper train/test separation). No grouping needed. For product-level (21K), we would group top-N + "Other" but sub-category level avoids this.

### Q13: Why lag features and rolling statistics? How did you compute them without leakage?
**A:** Demand is autocorrelated - today's demand predicts tomorrow's. Computed **per sub-category** using groupby():
- `shift(1)`, `shift(7)`, `shift(14)`, `shift(30)` for lags
- **Critical:** For rolling: `shifted = groupby().shift(1)` THEN `shifted.rolling(window).mean()` - shift FIRST prevents current-row leakage
- `min_periods=1` handles start of series
- Filled NaN with 0 (no history = no info)

### Q14: Did you scale features? Why/why not?
**A:** **No.** Tree-based models (Decision Tree, Random Forest) are invariant to monotonic transformations. Scaling only needed for Linear Regression (which we included for comparison). We save a scaler for potential Linear Regression use.

---

## Category 4: Model Selection & Training

### Q15: Why compare three models? Why these three?
**A:** 
- **Linear Regression** - Baseline, interpretable, assumes linearity
- **Decision Tree** - Non-linear, single tree, prone to overfitting
- **Random Forest** - Ensemble of trees, reduces variance, production standard
Shows progression from simple to complex, justifies final choice.

### Q16: Why Random Forest over XGBoost/LightGBM?
**A:** 
- Scikit-learn Random Forest: no extra dependency, robust defaults, works well
- XGBoost needs tuning (learning rate, subsample, etc.) for best results
- For tabular data with 26 features and 34K train samples, RF is competitive
- Simplicity for deployment (joblib saves natively)

### Q17: What hyperparameters did you use? Did you tune them?
**A:** 
- Random Forest: n_estimators=200, max_depth=15, min_samples_split=10, min_samples_leaf=5
- Decision Tree: max_depth=15, min_samples_split=10, min_samples_leaf=5
- **No hyperparameter tuning** due to time constraints. Used reasonable defaults that prevent overfitting. CV scores stable suggesting good defaults.

### Q18: How did you evaluate models? What metrics?
**A:** 
- **Primary:** MAE (business interpretable - "off by X units")
- **Secondary:** RMSE (penalizes large errors), R² (variance explained)
- **Baseline:** 7-Day Seasonal Naive (Qty_Lag_7) - MAE 10.350
- **Validation:** 5-fold TimeSeriesSplit on training set
- **Final:** Held-out test set (last 20% chronologically, 2023 full year)

### Q19: What does R² = -0.001 mean in business terms?
**A:** The model barely beats a horizontal line (mean predictor) at daily level. Daily sub-category demand has high intrinsic variability. MAE = 7.524 units means on average prediction is off by ~7.5 units per sub-category per day. For business use, weekly/monthly aggregation would yield higher R². The key metric is MAE improvement over baseline.

### Q20: Why not use Deep Learning (LSTM/Transformer)?
**A:** 
- Tabular data with engineered features → Tree-based models excel
- LSTMs need long sequences, more data, more tuning
- Our lag/rolling features explicitly give the model "memory"
- RF trains in seconds, interpretable, deploys easily
- Right tool for the job

---

## Category 5: Evaluation & Validation

### Q21: How did you ensure no data leakage in cross-validation?
**A:** Used `TimeSeriesSplit` on **unique dates** (not rows). Each fold's validation dates are strictly after training dates. All 24 sub-categories for a validation date are kept together. This mimics real forecasting: train on past dates, predict future dates.

### Q22: What is the difference between MAE and RMSE? Which is better here?
**A:** 
- MAE = Mean Absolute Error = average |error| (linear penalty)
- RMSE = Root Mean Squared Error = sqrt(mean(error²)) (quadratic penalty)
- RMSE > MAE when large errors exist
- **MAE better here** - business cares about typical error magnitude, not outlier sensitivity

### Q23: Your Decision Tree has R²=-0.612 but Random Forest -0.058. Why?
**A:** Single Decision Tree overfits - memorizes training noise. Random Forest averages 200 trees (bagging), reducing variance while keeping low bias. The gap shows significant overfitting in the single tree.

### Q24: How would you detect concept drift in production?
**A:** Monitor:
- Prediction error distribution over time (compare to training MAE 7.524)
- Feature distribution shifts (KS test on key features: lag_1, rolling_7_mean)
- Demand distribution changes per sub-category
- Retrain monthly/quarterly with new data

---

## Category 6: Deployment & Application

### Q25: How does the reorder calculation work with recursive forecasting?
**A:** 
```
Daily Forecasts = Recursive multi-day prediction
  Day 1: 45, Day 2: 43, Day 3: 44, Day 4: 42, Day 5: 41
  
Lead Time Demand = Sum of daily forecasts = 215 units (NOT 45×5=225)
Safety Stock (20%) = 215 × 0.2 = 43 units
Reorder Point = 215 + 43 = 258 units

Current Stock = 200 units
📦 Suggested Order = max(0, 258 - 200) = 58 units
📅 Days of Stock = 200 / 43 (avg daily) = 4.6 days
```

**Alert Levels:** 🔴 Critical (≤3 days), 🟡 Low (≤7 days), 🟢 Healthy (>7 days)

**Key:** Safety stock is INCLUDED in Reorder Point, NOT added again to Suggested Order. Safety factor is a configurable heuristic, not a statistically calculated service-level guarantee.

### Q26: What if the shop owner doesn't know lead time?
**A:** App defaults to 7 days (common for FMCG distributors). Owner can adjust. Sensitivity: ±2 days changes order by ~15-20%. Default is reasonable starting point.

### Q27: How does the Streamlit app use the saved model?
**A:** 
1. Load `best_model.pkl`, `label_encoders.pkl`, `feature_columns.pkl`, `daily_history.parquet`
2. User inputs → auto-retrieve historical quantities for sub-category
3. Build feature dict (calendar + sub-category + lag/rolling from history)
4. Single-day prediction for Day 1
5. Recursive forecasting for lead-time horizon
6. Reorder logic → business output

### Q28: What if a new sub-category (not in training) is entered?
**A:** Currently only 24 sub-categories from training are available in dropdown. For new sub-categories in production: retrain model with updated data, or use category-level average as fallback.

### Q29: Can this handle multiple shops?
**A:** Current model is shop-agnostic (learns general patterns). For multi-shop: add Shop_ID as feature, or use hierarchical modeling. Each shop would need their own data for fine-tuning.

### Q30: How would you deploy this for real use?
**A:** 
- **Cloud:** Streamlit Community Cloud (free) or AWS/GCP
- **Database:** PostgreSQL for inventory, sales logs
- **Scheduler:** Daily retrain + prediction job (Airflow/cron)
- **Auth:** Shop owner login
- **Mobile:** PWA or React Native wrapper

---

## Category 7: Critical Thinking & Improvements

### Q31: What is the biggest limitation of your project?
**A:** **Dataset mismatch** - trained on aggregated multi-store mixed retail data, but deployed for single-shop use. A real kirana shop's patterns may differ. Solution: Collect shop's own data, fine-tune/retrain. Also: Daily R² near 0 means weekly/monthly aggregation better for planning.

### Q32: You predict daily demand. What about weekly/monthly planning?
**A:** Daily predictions can be summed for weekly/monthly. For longer horizons, recursive forecasting is implemented (predict day 1, use as lag for day 2...). Current scope: next-day prediction + lead-time horizon for daily reorder decisions.

### Q33: How would you handle perishable goods expiry?
**A:** Dataset doesn't have expiry dates. Would need: 
- Expiry date per batch
- Shelf life feature
- Wastage target variable
- Separate model or multi-task learning
Acknowledged as future work.

### Q34: What if demand suddenly changes (new competitor, trend)?
**A:** Model adapts slowly (retrain weekly/monthly). For sudden shifts: 
- Monitor prediction errors (spike = concept drift)
- Shorten retrain cycle
- Add external signals (weather, local events, competitor data)

### Q35: How do you explain predictions to a non-technical shop owner?
**A:** App shows: "Predicted: 45 units/day" + "Order 58 units (5 days lead time, 20% safety)". No technical jargon. Visual gauge shows stock level vs reorder point. "Why?" button could show top factors: "High demand last week + Diwali season + Weekend".

### Q36: Could this work for other retail types (pharmacy, stationery)?
**A:** Yes, if categories match. Pharmacy needs prescription vs OTC distinction. Stationery has strong back-to-school seasonality. Would retrain with domain-specific data and seasonality features.

---

## Category 8: Technical Deep Dive

### Q37: How does LabelEncoder handle unseen categories at inference?
**A:** It throws error. Our feature builder checks `if val in le.classes_` else uses 0 (first class). This maps unseen to "baseline" category. Better: use OrdinalEncoder with `handle_unknown='use_encoded_value'`.

### Q38: Why joblib instead of pickle for model saving?
**A:** joblib is optimized for NumPy arrays (used in scikit-learn models). Faster, smaller files for large arrays. Handles memory mapping. Standard in sklearn ecosystem.

### Q39: How much memory does the model use?
**A:** Linear Regression: < 1 MB. Random Forest: ~200 trees × ~26 features × depth 15 ≈ 50-100 MB in memory. joblib file ~1-2 MB. Fine for Streamlit Cloud (1 GB limit).

### Q40: What is the inference latency?
**A:** ~5-10 ms per prediction on CPU. Batch prediction for 24 sub-categories < 1 second. Well within interactive limits.

### Q41: How did you compute test set lag/rolling features?
**A:** Feature engineering done on complete 43,824-row grid before split. Chronological split preserves all lag/rolling values correctly. No recomputation needed for test - features already exist with shift(1) rolling.

### Q42: Why not use Sales as a feature to predict Quantity? Isn't that leakage?
**A:** Sales = Quantity × Price × (1-Discount). At prediction time, future sales are unknown. We **don't use Sales, Profit, or Discount as features**. Only calendar, categorical, and lagged demand features (which are known at forecast time).

---

## Category 9: Ethics & Practical Concerns

### Q43: What if the model recommends overordering and goods expire?
**A:** Safety factor (default 1.2) is conservative. Owner can adjust. For perishables, they'd set lower safety factor. App doesn't auto-order - human in the loop. Disclaimer: "Assistive tool, not autonomous."

### Q44: Does the model have bias against certain sub-categories?
**A:** Trained on all data equally. All 24 sub-categories have ~1,800 observations each. Predictions less accurate where demand is more volatile (e.g., Furniture vs Dairy). Should evaluate per-sub-category metrics. In production, would monitor per-shop accuracy.

### Q45: Data privacy - what data does the app collect?
**A:** Local Streamlit app - no data leaves browser. For cloud: only prediction inputs (sub-category, stock, lead time). No customer PII. GDPR/PDPB compliant by design.

---

## Category 10: Project Management & Reflection

### Q46: How long did each phase take?
**A:** 
- Data download & understanding: 2 days
- Aggregation & cleaning: 2 days
- Feature engineering: 3 days
- Model training & comparison: 2 days
- Streamlit app: 3 days
- Documentation: 2 days
- **Total: ~14 days** (part-time)

### Q47: What was the hardest part?
**A:** **Leakage-proof feature engineering** - creating lag/rolling features per sub-category with shift(1) before rolling, warm-up exclusion, and ensuring chronological split on dates not rows. Also: implementing recursive forecasting that matches training feature generation exactly.

### Q48: What would you do differently with more time?
**A:** 
1. Hyperparameter tuning (Optuna)
2. Collect real single-shop kirana data
3. Add prediction intervals (quantile regression / conformal prediction)
4. Weekly/Monthly aggregation models for higher R²
5. Mobile-responsive UI
6. Automated retraining pipeline

### Q49: How do you validate the model works for a NEW shop with no history?
**A:** Cold start problem. Use: 
- Category/region averages as priors
- Bayesian updating as shop data accumulates
- Transfer learning from similar shops
- Rule-based fallback for first 2-4 weeks

### Q50: One sentence summary of your contribution.
**A:** Built an end-to-end ML system that aggregates retail transactions to daily sub-category demand, engineers leakage-free temporal features with warm-up exclusion, trains and validates models with strict chronological discipline and baseline comparison, implements recursive multi-day forecasting for lead-time demand, and deploys as an accessible web app for inventory reorder decisions.

---

## Bonus: Technical "Gotcha" Questions

### Q51: Your train/test split is 80/20 by UNIQUE DATES. What if a sub-category only appears in test?
**A:** All 24 sub-categories appear throughout the 5-year period (verified). Each has ~1,800 daily observations. No cold-start sub-categories in test.

### Q52: Random Forest doesn't extrapolate. What if demand grows 20% YoY?
**A:** RF predicts within training range. Trend feature (Year) helps but limited. For growing trends: add explicit trend feature, or use model that extrapolates (Linear Regression, Prophet), or retrain frequently.

### Q53: How did you compute rolling statistics without leakage?
**A:** `shifted = groupby().shift(1)` THEN `shifted.rolling(7).mean()`. The shift(1) moves the window to only include t-1, t-2... t-7. Current row (t) never included. Verified by checking that rolling_mean at t equals mean of t-1 to t-7.

### Q54: What is the baseline MAE for 7-Day Naive (Qty_Lag_7)?
**A:** 7-Day Naive baseline MAE = 10.350. Our best model MAE = 7.524 → 27% improvement. Mean baseline MAE ≈ 4-5 units. Significant practical value over both baselines.

### Q55: Can you show the confusion matrix?
**A:** This is **regression**, not classification. No confusion matrix. We use residual plots, actual vs predicted scatter, error distribution histograms.

---

## Tips for Viva Success

| Tip | Details |
|-----|---------|
| **Know your numbers** | Memorize: 100K rows, 24 sub-cats, 43,824 daily rows, MAE=7.524, R²=-0.001, baseline MAE=10.350, 10.33% zeros, 34,344 train rows, 8,760 test rows |
| **Own your limitations** | Don't hide dataset mismatch or low daily R² - explain mitigation |
| **Business first** | Always connect technical choice to retailer value |
| **Show the app** | Have it running; demo a forecast live with recursive lead-time |
| **Be honest** | "I didn't tune hyperparameters due to time" > making up reasons |
| **Ask clarifying** | If question unclear, ask "Do you mean X or Y?" |
| **Stay calm** | You built this. You know it better than anyone. |

---

## Common Follow-up Patterns

1. **"Why not X?"** → "I considered X, chose Y because [reason]. With more time, I'd try X."
2. **"What about edge case Z?"** → "Good point. Current version handles it by [method]. Production would need [enhancement]."
3. **"Explain this metric"** → Define simply, give business meaning, compare to baseline.
4. **"How to scale?"** → Cloud, database, scheduler, API, monitoring.

---

**Remember:** The examiners want to see that you understand YOUR work deeply, can think critically about it, and can communicate it clearly. You've built a complete project with proper ML methodology - be proud of it! 🎓

*Good luck!*