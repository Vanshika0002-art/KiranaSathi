"""Train and evaluate KiranaSathi daily and weekly models on data/favorita_train.csv."""

import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecasting import GROCERY_FAMILIES, KIRANA_FAMILY_CATEGORIES, build_weekly_history


DAILY_FEATURE_COLS = [
    "store_nbr",
    "Sub_Category_encoded",
    "Category_encoded",
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "WeekOfYear",
    "Quarter",
    "IsWeekend",
    "IsMonthEnd",
    "Qty_Lag_1",
    "Qty_Lag_7",
    "Qty_Lag_14",
    "Qty_Lag_28",
    "Qty_Rolling_7_Mean",
    "Qty_Rolling_7_Std",
    "Qty_Rolling_28_Mean",
    "Qty_Rolling_28_Std",
]

WEEKLY_FEATURE_COLS = [
    "store_nbr",
    "Sub_Category_encoded",
    "Category_encoded",
    "Month",
    "Quarter",
    "WeekOfYear",
    "Year",
    "Weekly_Lag_1",
    "Weekly_Lag_2",
    "Weekly_Lag_4",
    "Weekly_Lag_8",
    "Weekly_Rolling_4_Mean",
    "Weekly_Rolling_8_Mean",
]


def eval_metrics(y_true, y_pred) -> dict:
    """Compute MAE, RMSE, and R2 with non-negative forecast clipping."""
    preds = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    actuals = np.asarray(y_true, dtype=float)
    return {
        "mae": float(mean_absolute_error(actuals, preds)),
        "rmse": float(np.sqrt(mean_squared_error(actuals, preds))),
        "r2": float(r2_score(actuals, preds)),
    }


def compare_models(X_train, y_train, X_test, y_test, is_weekly: bool = False):
    """Fit Linear Regression, Decision Tree, and Random Forest; return results and best model."""
    leaf = 10 if is_weekly else 20
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=leaf, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=50,
            max_depth=14,
            min_samples_leaf=leaf,
            n_jobs=-1,
            random_state=42,
        ),
    }

    comparison = {}
    fitted = {}
    for name, model in candidates.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = eval_metrics(y_test, preds)
        metrics["fit_seconds"] = round(time.time() - t0, 2)
        comparison[name] = metrics
        fitted[name] = model
        print(
            f"  {name:18s} | MAE: {metrics['mae']:8.3f} | "
            f"RMSE: {metrics['rmse']:8.3f} | R2: {metrics['r2']:.4f} ({metrics['fit_seconds']}s)"
        )

    best_name = min(comparison, key=lambda k: comparison[k]["mae"])
    best_model = fitted[best_name]
    if hasattr(best_model, "n_jobs"):
        best_model.n_jobs = 1
    return best_name, best_model, comparison


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "favorita_train.csv")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    print("1. Loading and filtering favorita_train.csv to grocery kirana families...")
    raw = pd.read_csv(data_path, parse_dates=["date"])
    raw = raw[raw["family"].isin(GROCERY_FAMILIES)].copy()

    print("2. Aggregating demand by store_nbr, family, and date...")
    daily = raw.groupby(["store_nbr", "family", "date"], as_index=False)["sales"].sum()
    daily = daily.rename(columns={"family": "Sub-Category", "date": "Order Date", "sales": "Daily_Quantity"})
    daily["Category"] = daily["Sub-Category"].map(KIRANA_FAMILY_CATEGORIES)
    daily = daily.sort_values(["store_nbr", "Sub-Category", "Order Date"]).reset_index(drop=True)

    # Label encoders
    subcat_encoder = LabelEncoder()
    category_encoder = LabelEncoder()
    daily["Sub_Category_encoded"] = subcat_encoder.fit_transform(daily["Sub-Category"])
    daily["Category_encoded"] = category_encoder.fit_transform(daily["Category"])
    encoders = {"Sub_Category": subcat_encoder, "Category": category_encoder}

    # Mapping CSVs
    subcat_map = (
        daily[["Sub-Category", "Sub_Category_encoded", "Category_encoded"]]
        .drop_duplicates()
        .sort_values("Sub-Category")
        .rename(columns={"Sub-Category": "Sub_Category"})
        .reset_index(drop=True)
    )
    subcat_map["Sub_Category_Name"] = subcat_map["Sub_Category"]
    subcat_map = subcat_map[["Sub_Category", "Sub_Category_encoded", "Sub_Category_Name", "Category_encoded"]]

    category_map = (
        daily[["Category", "Category_encoded"]]
        .drop_duplicates()
        .sort_values("Category_encoded")
        .reset_index(drop=True)
    )

    # Save daily history parquet for inference & analytics
    history_cols = [
        "store_nbr",
        "Sub-Category",
        "Category",
        "Order Date",
        "Daily_Quantity",
        "Sub_Category_encoded",
        "Category_encoded",
    ]
    history_df = daily[history_cols].copy()
    history_df.to_parquet(os.path.join(models_dir, "daily_history.parquet"), index=False)

    print("3. Engineering daily date, lag, and rolling features...")
    daily["Year"] = daily["Order Date"].dt.year
    daily["Month"] = daily["Order Date"].dt.month
    daily["Day"] = daily["Order Date"].dt.day
    daily["DayOfWeek"] = daily["Order Date"].dt.dayofweek
    daily["WeekOfYear"] = daily["Order Date"].dt.isocalendar().week.astype(int)
    daily["Quarter"] = daily["Order Date"].dt.quarter
    daily["IsWeekend"] = (daily["DayOfWeek"] >= 5).astype(int)
    daily["IsMonthEnd"] = (daily["Day"] >= 28).astype(int)

    grouped_qty = daily.groupby(["store_nbr", "Sub-Category"])["Daily_Quantity"]
    for lag in [1, 7, 14, 28]:
        daily[f"Qty_Lag_{lag}"] = grouped_qty.shift(lag)

    shifted = grouped_qty.shift(1)
    grp_keys = [daily["store_nbr"], daily["Sub-Category"]]
    daily["Qty_Rolling_7_Mean"] = shifted.groupby(grp_keys).transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    daily["Qty_Rolling_7_Std"] = shifted.groupby(grp_keys).transform(
        lambda s: s.rolling(7, min_periods=1).std()
    ).fillna(0.0)
    daily["Qty_Rolling_28_Mean"] = shifted.groupby(grp_keys).transform(
        lambda s: s.rolling(28, min_periods=1).mean()
    )
    daily["Qty_Rolling_28_Std"] = shifted.groupby(grp_keys).transform(
        lambda s: s.rolling(28, min_periods=1).std()
    ).fillna(0.0)

    total_grid_rows = len(daily)
    zero_sale_days = int((daily["Daily_Quantity"] == 0).sum())

    # Exclude 28-day warmup per (store_nbr, family)
    daily["warmup_idx"] = daily.groupby(["store_nbr", "Sub-Category"]).cumcount()
    daily_model_df = daily[daily["warmup_idx"] >= 28].dropna(subset=DAILY_FEATURE_COLS).reset_index(drop=True)

    unique_dates = sorted(daily_model_df["Order Date"].unique())
    split_idx = int(len(unique_dates) * 0.8)
    split_date = pd.Timestamp(unique_dates[split_idx])

    train_df = daily_model_df[daily_model_df["Order Date"] < split_date]
    test_df = daily_model_df[daily_model_df["Order Date"] >= split_date]

    X_train, y_train = train_df[DAILY_FEATURE_COLS], train_df["Daily_Quantity"]
    X_test, y_test = test_df[DAILY_FEATURE_COLS], test_df["Daily_Quantity"]

    print(f"\n4. Daily Chronological Validation (Split: {split_date.date()}):")
    naive_metrics = eval_metrics(y_test, test_df["Qty_Lag_7"])
    rolling_baseline_metrics = eval_metrics(y_test, test_df["Qty_Rolling_7_Mean"])
    print(
        f"  Baseline (Lag-7)   | MAE: {naive_metrics['mae']:8.3f} | "
        f"RMSE: {naive_metrics['rmse']:8.3f} | R2: {naive_metrics['r2']:.4f}"
    )
    print(
        f"  Baseline (Roll-7)  | MAE: {rolling_baseline_metrics['mae']:8.3f} | "
        f"RMSE: {rolling_baseline_metrics['rmse']:8.3f} | R2: {rolling_baseline_metrics['r2']:.4f}"
    )

    best_daily_name, best_daily_model, daily_comparison = compare_models(
        X_train, y_train, X_test, y_test, is_weekly=False
    )
    best_daily_metrics = daily_comparison[best_daily_name]
    beats_baseline = best_daily_metrics["mae"] < naive_metrics["mae"]
    print(f"  -> Selected Daily Model: {best_daily_name} (Beats Baseline: {beats_baseline})")

    # Fit scaler for artifact compatibility
    scaler = StandardScaler()
    scaler.fit(X_train)

    print("\n5. Building and evaluating Weekly Demand models...")
    weekly_df = build_weekly_history(history_df)
    weekly_df["warmup_idx"] = weekly_df.groupby(["store_nbr", "Sub-Category"]).cumcount()
    weekly_model_df = weekly_df[weekly_df["warmup_idx"] >= 8].reset_index(drop=True)

    unique_weeks = sorted(weekly_model_df["Week_Start"].unique())
    w_split_idx = int(len(unique_weeks) * 0.8)
    w_split_date = pd.Timestamp(unique_weeks[w_split_idx])

    w_train = weekly_model_df[weekly_model_df["Week_Start"] < w_split_date]
    w_test = weekly_model_df[weekly_model_df["Week_Start"] >= w_split_date]

    w_naive = eval_metrics(w_test["Weekly_Quantity"], w_test["Weekly_Lag_1"])
    w_roll4 = eval_metrics(w_test["Weekly_Quantity"], w_test["Weekly_Rolling_4_Mean"])
    print(
        f"  Baseline (Lag-1)   | MAE: {w_naive['mae']:8.3f} | "
        f"RMSE: {w_naive['rmse']:8.3f} | R2: {w_naive['r2']:.4f}"
    )
    print(
        f"  Baseline (Roll-4)  | MAE: {w_roll4['mae']:8.3f} | "
        f"RMSE: {w_roll4['rmse']:8.3f} | R2: {w_roll4['r2']:.4f}"
    )

    best_weekly_name, best_weekly_model, weekly_comparison = compare_models(
        w_train[WEEKLY_FEATURE_COLS],
        w_test["Weekly_Quantity"] if False else w_train["Weekly_Quantity"],
        w_test[WEEKLY_FEATURE_COLS],
        w_test["Weekly_Quantity"],
        is_weekly=True,
    )
    best_weekly_metrics = weekly_comparison[best_weekly_name]
    weekly_beats_baseline = best_weekly_metrics["mae"] < min(w_naive["mae"], w_roll4["mae"])
    print(f"  -> Selected Weekly Model: {best_weekly_name} (Beats Baseline: {weekly_beats_baseline})")

    print("\n6. Saving artifacts to models/...")
    joblib.dump(best_daily_model, os.path.join(models_dir, "best_model.pkl"), compress=3)
    joblib.dump(best_weekly_model, os.path.join(models_dir, "weekly_demand_model.pkl"), compress=3)
    joblib.dump(DAILY_FEATURE_COLS, os.path.join(models_dir, "feature_columns.pkl"))
    joblib.dump(WEEKLY_FEATURE_COLS, os.path.join(models_dir, "weekly_feature_columns.pkl"))
    joblib.dump(encoders, os.path.join(models_dir, "label_encoders.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    subcat_map.to_csv(os.path.join(models_dir, "subcat_mapping.csv"), index=False)
    category_map.to_csv(os.path.join(models_dir, "category_mapping.csv"), index=False)

    stats = {
        "dataset_name": "favorita_train.csv",
        "best_model_name": best_daily_name,
        "test_mae": best_daily_metrics["mae"],
        "test_rmse": best_daily_metrics["rmse"],
        "test_r2": best_daily_metrics["r2"],
        "baseline_name": "7-Day Seasonal Naive (Lag-7)",
        "baseline_mae": naive_metrics["mae"],
        "baseline_rmse": naive_metrics["rmse"],
        "baseline_r2": naive_metrics["r2"],
        "rolling_baseline_mae": rolling_baseline_metrics["mae"],
        "rolling_baseline_rmse": rolling_baseline_metrics["rmse"],
        "rolling_baseline_r2": rolling_baseline_metrics["r2"],
        "beats_baseline": beats_baseline,
        "daily_model_comparison": daily_comparison,
        "weekly_best_model_name": best_weekly_name,
        "weekly_test_mae": best_weekly_metrics["mae"],
        "weekly_test_rmse": best_weekly_metrics["rmse"],
        "weekly_test_r2": best_weekly_metrics["r2"],
        "weekly_baseline_mae": w_naive["mae"],
        "weekly_baseline_rmse": w_naive["rmse"],
        "weekly_baseline_r2": w_naive["r2"],
        "weekly_rolling_baseline_mae": w_roll4["mae"],
        "weekly_rolling_baseline_rmse": w_roll4["rmse"],
        "weekly_rolling_baseline_r2": w_roll4["r2"],
        "weekly_beats_baseline": weekly_beats_baseline,
        "weekly_model_comparison": weekly_comparison,
        "train_date_min": str(daily_model_df["Order Date"].min()),
        "train_date_max": str(train_df["Order Date"].max()),
        "test_date_min": str(test_df["Order Date"].min()),
        "test_date_max": str(test_df["Order Date"].max()),
        "features": DAILY_FEATURE_COLS,
        "weekly_features": WEEKLY_FEATURE_COLS,
        "sub_categories": GROCERY_FAMILIES,
        "n_sub_categories": len(GROCERY_FAMILIES),
        "stores": sorted(int(s) for s in daily["store_nbr"].unique()),
        "n_stores": int(daily["store_nbr"].nunique()),
        "total_grid_rows": total_grid_rows,
        "train_rows_before_warmup": int((daily["Order Date"] < split_date).sum()),
        "train_rows_after_warmup": len(train_df),
        "test_rows": len(test_df),
        "zero_sale_days": zero_sale_days,
        "zero_sale_pct": float(zero_sale_days / total_grid_rows * 100.0),
        "sales_days_pct": float((total_grid_rows - zero_sale_days) / total_grid_rows * 100.0),
    }
    joblib.dump(stats, os.path.join(models_dir, "train_stats.pkl"))
    print("Done! All artifacts saved.")


if __name__ == "__main__":
    main()
