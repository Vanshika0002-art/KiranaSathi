"""Shared feature engineering, recursive forecasting, and inventory reorder helpers."""

import math
from datetime import timedelta
import numpy as np
import pandas as pd

KIRANA_FAMILY_CATEGORIES = {
    "BEVERAGES": "Beverages",
    "BREAD/BAKERY": "Bakery & Bread",
    "CLEANING": "Household & Personal Care",
    "DAIRY": "Dairy & Eggs",
    "DELI": "Staples & Packaged Groceries",
    "EGGS": "Dairy & Eggs",
    "FROZEN FOODS": "Frozen & Prepared Foods",
    "GROCERY I": "Staples & Packaged Groceries",
    "GROCERY II": "Staples & Packaged Groceries",
    "HOME CARE": "Household & Personal Care",
    "MEATS": "Meat, Poultry & Seafood",
    "PERSONAL CARE": "Household & Personal Care",
    "POULTRY": "Meat, Poultry & Seafood",
    "PREPARED FOODS": "Frozen & Prepared Foods",
    "PRODUCE": "Fresh Produce",
    "SEAFOOD": "Meat, Poultry & Seafood",
}

GROCERY_FAMILIES = sorted(KIRANA_FAMILY_CATEGORIES.keys())


def build_daily_feature_row(
    store_nbr: int,
    subcat_encoded: int,
    category_encoded: int,
    current_date: pd.Timestamp,
    hist: list,
) -> dict:
    """Build a single-day feature dictionary for daily demand prediction."""
    ts = pd.Timestamp(current_date)
    roll7 = hist[-7:] if len(hist) >= 7 else hist
    roll28 = hist[-28:] if len(hist) >= 28 else hist

    return {
        "store_nbr": int(store_nbr),
        "Sub_Category_encoded": int(subcat_encoded),
        "Category_encoded": int(category_encoded),
        "Year": int(ts.year),
        "Month": int(ts.month),
        "Day": int(ts.day),
        "DayOfWeek": int(ts.dayofweek),
        "WeekOfYear": int(ts.isocalendar().week),
        "Quarter": int(ts.quarter),
        "IsWeekend": 1 if ts.dayofweek >= 5 else 0,
        "IsMonthEnd": 1 if ts.day >= 28 else 0,
        "Qty_Lag_1": float(hist[-1]) if len(hist) >= 1 else 0.0,
        "Qty_Lag_7": float(hist[-7]) if len(hist) >= 7 else 0.0,
        "Qty_Lag_14": float(hist[-14]) if len(hist) >= 14 else 0.0,
        "Qty_Lag_28": float(hist[-28]) if len(hist) >= 28 else 0.0,
        "Qty_Rolling_7_Mean": float(np.mean(roll7)) if roll7 else 0.0,
        "Qty_Rolling_7_Std": float(np.std(roll7)) if len(roll7) > 1 else 0.0,
        "Qty_Rolling_28_Mean": float(np.mean(roll28)) if roll28 else 0.0,
        "Qty_Rolling_28_Std": float(np.std(roll28)) if len(roll28) > 1 else 0.0,
    }


def recursive_forecast(
    model,
    feature_cols: list,
    store_nbr: int,
    subcat_encoded: int,
    category_encoded: int,
    start_date,
    lead_time_days: int,
    historical_quantities,
) -> dict:
    """Recursively forecast daily demand over lead_time_days for a store and family."""
    hist = [float(x) for x in historical_quantities]
    if len(hist) < 28:
        hist = [0.0] * (28 - len(hist)) + hist

    daily_forecasts = []
    current_date = pd.Timestamp(start_date)

    for _ in range(int(lead_time_days)):
        row = build_daily_feature_row(
            store_nbr=store_nbr,
            subcat_encoded=subcat_encoded,
            category_encoded=category_encoded,
            current_date=current_date,
            hist=hist,
        )
        X = pd.DataFrame([row])[feature_cols]
        pred = max(0.0, float(model.predict(X)[0]))
        daily_forecasts.append(pred)
        hist.append(pred)
        current_date += timedelta(days=1)

    return {
        "daily_forecasts": daily_forecasts,
        "lead_time_demand": float(sum(daily_forecasts)),
    }


def build_weekly_history(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate store-family daily history into Monday-start weekly history."""
    df = daily_df.copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Week_Start"] = df["Order Date"] - pd.to_timedelta(
        df["Order Date"].dt.dayofweek, unit="D"
    )

    group_cols = ["store_nbr", "Sub-Category"] if "store_nbr" in df.columns else ["Sub-Category"]
    weekly = (
        df.groupby(group_cols + ["Week_Start"], as_index=False)
        .agg(
            Weekly_Quantity=("Daily_Quantity", "sum"),
            days_in_week=("Order Date", "nunique"),
            Sub_Category_encoded=("Sub_Category_encoded", "first"),
            Category_encoded=("Category_encoded", "first"),
        )
    )
    weekly = weekly[weekly["days_in_week"] >= 6].sort_values(
        group_cols + ["Week_Start"]
    ).reset_index(drop=True)

    weekly["Year"] = weekly["Week_Start"].dt.year
    weekly["Month"] = weekly["Week_Start"].dt.month
    weekly["Quarter"] = weekly["Week_Start"].dt.quarter
    weekly["WeekOfYear"] = weekly["Week_Start"].dt.isocalendar().week.astype(int)

    grouped = weekly.groupby(group_cols)["Weekly_Quantity"]
    for lag in [1, 2, 4, 8]:
        weekly[f"Weekly_Lag_{lag}"] = grouped.shift(lag).fillna(0.0)

    shifted = grouped.shift(1)
    shift_groups = [weekly[c] for c in group_cols]
    weekly["Weekly_Rolling_4_Mean"] = (
        shifted.groupby(shift_groups)
        .transform(lambda s: s.rolling(window=4, min_periods=1).mean())
        .fillna(0.0)
    )
    weekly["Weekly_Rolling_8_Mean"] = (
        shifted.groupby(shift_groups)
        .transform(lambda s: s.rolling(window=8, min_periods=1).mean())
        .fillna(0.0)
    )
    return weekly


def recursive_weekly_forecast(
    model,
    feature_cols: list,
    store_nbr: int,
    subcat_encoded: int,
    category_encoded: int,
    start_week,
    lead_time_weeks: int,
    weekly_quantities,
) -> dict:
    """Recursively forecast weekly demand over lead_time_weeks for a store and family."""
    hist = [float(x) for x in weekly_quantities]
    if len(hist) < 8:
        hist = [0.0] * (8 - len(hist)) + hist

    current_week = pd.Timestamp(start_week)
    weekly_forecasts = []

    for _ in range(int(lead_time_weeks)):
        roll4 = hist[-4:] if len(hist) >= 4 else hist
        roll8 = hist[-8:] if len(hist) >= 8 else hist
        features = {
            "store_nbr": int(store_nbr),
            "Sub_Category_encoded": int(subcat_encoded),
            "Category_encoded": int(category_encoded),
            "Month": int(current_week.month),
            "Quarter": int(current_week.quarter),
            "WeekOfYear": int(current_week.isocalendar().week),
            "Year": int(current_week.year),
            "Weekly_Lag_1": float(hist[-1]) if len(hist) >= 1 else 0.0,
            "Weekly_Lag_2": float(hist[-2]) if len(hist) >= 2 else 0.0,
            "Weekly_Lag_4": float(hist[-4]) if len(hist) >= 4 else 0.0,
            "Weekly_Lag_8": float(hist[-8]) if len(hist) >= 8 else 0.0,
            "Weekly_Rolling_4_Mean": float(np.mean(roll4)) if roll4 else 0.0,
            "Weekly_Rolling_8_Mean": float(np.mean(roll8)) if roll8 else 0.0,
        }
        X = pd.DataFrame([features])[feature_cols]
        pred = max(0.0, float(model.predict(X)[0]))
        weekly_forecasts.append(pred)
        hist.append(pred)
        current_week += timedelta(weeks=1)

    return {
        "weekly_forecasts": weekly_forecasts,
        "total_demand": float(sum(weekly_forecasts)),
    }


def calculate_inventory_metrics(
    horizon_forecasts: list,
    current_stock: float,
    horizon_days: int,
    safety_factor: float = 1.2,
) -> dict:
    """Compute lead-time demand, safety stock, reorder point, whole-unit order, and stock days."""
    lead_time_demand = float(sum(max(0.0, float(v)) for v in horizon_forecasts))
    safety_stock = lead_time_demand * max(0.0, float(safety_factor) - 1.0)
    reorder_point = lead_time_demand + safety_stock
    suggested_order = int(math.ceil(max(0.0, reorder_point - float(current_stock))))

    avg_daily_demand = lead_time_demand / max(int(horizon_days), 1)
    if avg_daily_demand > 1e-6:
        days_of_stock = round(float(current_stock) / avg_daily_demand, 1)
    else:
        days_of_stock = 999.0 if float(current_stock) > 0 else 0.0

    return {
        "lead_time_demand": round(lead_time_demand, 1),
        "safety_stock": round(safety_stock, 1),
        "reorder_point": round(reorder_point, 1),
        "suggested_order": suggested_order,
        "days_of_stock": days_of_stock,
    }
