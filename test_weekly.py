import os
import sys
import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from forecasting import (
    build_weekly_history,
    calculate_inventory_metrics,
    recursive_weekly_forecast,
)

# Load weekly model artifacts
weekly_model = joblib.load("models/weekly_demand_model.pkl")
weekly_feature_cols = joblib.load("models/weekly_feature_columns.pkl")
history = pd.read_parquet("models/daily_history.parquet")
subcat_map = pd.read_csv("models/subcat_mapping.csv")
stats = joblib.load("models/train_stats.pkl")

print("Weekly model loaded:", type(weekly_model).__name__)
print("Weekly features:", weekly_feature_cols)
print("Weekly Test MAE:", round(stats["weekly_test_mae"], 3))
print("Weekly Test RMSE:", round(stats["weekly_test_rmse"], 3))
print("Weekly Test R2:", round(stats["weekly_test_r2"], 4))
print("Weekly Beats Baseline:", stats["weekly_beats_baseline"])

assert stats["weekly_beats_baseline"], "Weekly model must beat baseline!"

weekly_history = build_weekly_history(history)
print("Weekly history shape:", weekly_history.shape)

test_cases = [(1, "DAIRY"), (44, "DAIRY"), (1, "GROCERY I"), (1, "PRODUCE")]
start_week = weekly_history["Week_Start"].max() + pd.Timedelta(days=7)

weekly_week1 = {}
for store_nbr, sc in test_cases:
    info = subcat_map[subcat_map["Sub_Category_Name"] == sc].iloc[0]
    sc_enc = int(info["Sub_Category_encoded"])
    cat_enc = int(info["Category_encoded"])

    subcat_weekly = weekly_history[
        (weekly_history["store_nbr"] == store_nbr)
        & (weekly_history["Sub-Category"] == sc)
    ].sort_values("Week_Start")
    hist_quantities = subcat_weekly["Weekly_Quantity"].values
    print(f"\nStore #{store_nbr} | {sc}: {len(hist_quantities)} weeks, last={hist_quantities[-1]:.1f}")

    for lt in [1, 4]:
        result = recursive_weekly_forecast(
            weekly_model,
            weekly_feature_cols,
            store_nbr,
            sc_enc,
            cat_enc,
            start_week,
            lt,
            hist_quantities,
        )
        reorder = calculate_inventory_metrics(
            result["weekly_forecasts"], current_stock=500, horizon_days=lt * 7, safety_factor=1.2
        )
        assert all(w >= 0 for w in result["weekly_forecasts"])
        assert isinstance(reorder["suggested_order"], int)
        if lt == 1:
            weekly_week1[(store_nbr, sc)] = result["weekly_forecasts"][0]
        print(
            f"  LT={lt}w: forecasts={[round(f, 1) for f in result['weekly_forecasts']]}, "
            f"LTD={reorder['lead_time_demand']:.1f}, ROP={reorder['reorder_point']:.1f}, "
            f"Order={reorder['suggested_order']}"
        )

assert weekly_week1[(1, "DAIRY")] != weekly_week1[(44, "DAIRY")], "Store weekly forecasts should differ!"
assert weekly_week1[(1, "DAIRY")] != weekly_week1[(1, "GROCERY I")], "Product weekly forecasts should differ!"
print("\nAll weekly forecast tests passed!")
