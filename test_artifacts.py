import os
import sys
import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from forecasting import calculate_inventory_metrics, recursive_forecast

# Load artifacts
model = joblib.load("models/best_model.pkl")
features = joblib.load("models/feature_columns.pkl")
encoders = joblib.load("models/label_encoders.pkl")
subcat_map = pd.read_csv("models/subcat_mapping.csv")
history = pd.read_parquet("models/daily_history.parquet")
stats = joblib.load("models/train_stats.pkl")

print("Model:", type(model).__name__)
print("Features:", len(features))
print("Stores:", stats["n_stores"])
print("Grocery Product Families:", len(subcat_map))
print("History rows:", len(history))
print("Train rows (after warmup):", stats["train_rows_after_warmup"])
print("Test MAE:", round(stats["test_mae"], 3))
print("Test RMSE:", round(stats["test_rmse"], 3))
print("Test R2:", round(stats["test_r2"], 4))
print("Baseline MAE:", round(stats["baseline_mae"], 3))
print("Beats baseline:", stats["beats_baseline"])

assert stats["beats_baseline"], "Selected model must beat baseline!"
assert stats["test_r2"] > 0.85, f"Expected strong R2, got {stats['test_r2']}"
for excluded in ["Beds", "Chairs", "Sofas", "Tables", "Washing Machines", "Refrigerators"]:
    assert excluded not in subcat_map["Sub_Category_Name"].values, f"Unexpected non-kirana item: {excluded}"

# Test product-specific and store-specific differentiation
test_cases = [
    (1, "DAIRY"),
    (44, "DAIRY"),
    (1, "GROCERY I"),
    (44, "GROCERY I"),
    (1, "BEVERAGES"),
    (1, "PRODUCE"),
]
start_date = pd.Timestamp(stats["test_date_min"])
lead_times = [1, 3, 7]

preds_day1 = {}
for store_nbr, sc in test_cases:
    info = subcat_map[subcat_map["Sub_Category_Name"] == sc].iloc[0]
    sc_enc = int(info["Sub_Category_encoded"])
    cat_enc = int(info["Category_encoded"])

    hist = history[
        (history["store_nbr"] == store_nbr) & (history["Sub-Category"] == sc)
    ].sort_values("Order Date")["Daily_Quantity"].values

    for lt in lead_times:
        result = recursive_forecast(
            model, features, store_nbr, sc_enc, cat_enc, start_date, lt, hist
        )
        reorder = calculate_inventory_metrics(
            result["daily_forecasts"], current_stock=100, horizon_days=lt, safety_factor=1.2
        )
        assert all(d >= 0 for d in result["daily_forecasts"])
        assert isinstance(reorder["suggested_order"], int)
        if lt == 1:
            preds_day1[(store_nbr, sc)] = result["daily_forecasts"][0]
        print(
            f"Store #{store_nbr:2d} | {sc:12s} | LT={lt}d | "
            f"Daily={[round(d, 1) for d in result['daily_forecasts']]} | "
            f"LTD={reorder['lead_time_demand']:.1f} | ROP={reorder['reorder_point']:.1f} | "
            f"Order={reorder['suggested_order']}"
        )

assert preds_day1[(1, "DAIRY")] != preds_day1[(44, "DAIRY")], "Store predictions should differ!"
assert preds_day1[(1, "DAIRY")] != preds_day1[(1, "GROCERY I")], "Product predictions should differ!"
print("\nAll daily artifact tests passed!")
