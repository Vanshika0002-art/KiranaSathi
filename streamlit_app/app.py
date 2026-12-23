import os
import sys
import warnings
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from forecasting import (
    build_weekly_history,
    calculate_inventory_metrics,
    recursive_forecast,
    recursive_weekly_forecast,
)

warnings.filterwarnings("ignore")

# Page config
st.set_page_config(
    page_title="KiranaSathi - Store & Family Demand Forecasting",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .alert-low {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .note-box {
        background-color: #f5f5f5;
        border-left: 5px solid #9e9e9e;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
        font-size: 0.9rem;
        color: #666;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_artifacts():
    """Load all saved model components"""
    try:
        model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
        feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))
        encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
        stats = joblib.load(os.path.join(MODELS_DIR, "train_stats.pkl"))

        subcat_map = pd.read_csv(os.path.join(MODELS_DIR, "subcat_mapping.csv"))
        category_map = pd.read_csv(os.path.join(MODELS_DIR, "category_mapping.csv"))
        history = pd.read_parquet(os.path.join(MODELS_DIR, "daily_history.parquet"))

        # Load weekly model artifacts
        weekly_model = joblib.load(os.path.join(MODELS_DIR, "weekly_demand_model.pkl"))
        weekly_feature_cols = joblib.load(
            os.path.join(MODELS_DIR, "weekly_feature_columns.pkl")
        )

        # Build weekly history from daily data
        weekly_history = build_weekly_history(history)

        return (
            model,
            feature_cols,
            encoders,
            stats,
            subcat_map,
            category_map,
            history,
            weekly_model,
            weekly_feature_cols,
            weekly_history,
        )
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None, None, None, None, None, None, None


def compute_subcat_daily_means(daily_df):
    """Compute store- and product-family-specific mean daily demand."""
    group_cols = (
        ["store_nbr", "Sub-Category"]
        if "store_nbr" in daily_df.columns
        else ["Sub-Category"]
    )
    return daily_df.groupby(group_cols)["Daily_Quantity"].mean().to_dict()


def compute_subcat_weekly_means(weekly_df):
    """Compute store- and product-family-specific mean weekly demand."""
    group_cols = (
        ["store_nbr", "Sub-Category"]
        if "store_nbr" in weekly_df.columns
        else ["Sub-Category"]
    )
    return weekly_df.groupby(group_cols)["Weekly_Quantity"].mean().to_dict()


def forecast_daily_statistical(
    subcat_daily_mean, current_stock, lead_time_days, safety_factor=1.2
):
    """Daily forecast using store-family historical mean."""
    predicted_daily = max(0.0, float(subcat_daily_mean))
    daily_forecasts = [predicted_daily] * int(lead_time_days)
    reorder = calculate_inventory_metrics(
        horizon_forecasts=daily_forecasts,
        current_stock=current_stock,
        horizon_days=lead_time_days,
        safety_factor=safety_factor,
    )

    return {
        "predicted_daily": round(predicted_daily, 2),
        "daily_forecasts": daily_forecasts,
        **reorder,
    }


def forecast_weekly_statistical(
    subcat_weekly_mean, current_stock, lead_time_weeks, safety_factor=1.2
):
    """Weekly forecast using store-family historical weekly mean."""
    predicted_weekly = max(0.0, float(subcat_weekly_mean))
    weekly_forecasts = [predicted_weekly] * int(lead_time_weeks)
    reorder = calculate_inventory_metrics(
        horizon_forecasts=weekly_forecasts,
        current_stock=current_stock,
        horizon_days=int(lead_time_weeks) * 7,
        safety_factor=safety_factor,
    )

    return {
        "predicted_weekly": round(predicted_weekly, 2),
        "weekly_forecasts": weekly_forecasts,
        "total_demand": reorder["lead_time_demand"],
        "safety_stock": reorder["safety_stock"],
        "reorder_point": reorder["reorder_point"],
        "suggested_order": reorder["suggested_order"],
        "days_of_stock": reorder["days_of_stock"],
    }


# Load model
(
    model,
    feature_cols,
    encoders,
    stats,
    subcat_map,
    category_map,
    history,
    weekly_model,
    weekly_feature_cols,
    weekly_history,
) = load_model_artifacts()

if model is None or weekly_model is None:
    st.error("❌ Model not found! Please run `python src/train_models.py` first.")
    st.stop()

# Compute store- and product-family-specific demand averages
subcat_daily_means = compute_subcat_daily_means(history)
subcat_weekly_means = compute_subcat_weekly_means(weekly_history)
store_ids = sorted(int(s) for s in history["store_nbr"].unique())
ml_method_label = f"ML Model ({stats['best_model_name']} - Recommended)"
stat_method_label = "Statistical Mean (Store-Family Baseline)"

# Header
st.markdown('<div class="main-header">🏪 KiranaSathi</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Store & Product-Family Demand Forecasting & Reorder Assistant</div>',
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #1f77b4 0%, #2b5876 100%);
                    color: #ffffff; text-align: center; padding: 0.9rem 0.6rem;
                    border-radius: 10px; font-size: 1.4rem; font-weight: 700;
                    letter-spacing: 0.5px; margin-bottom: 0.75rem;">
            🏪 KiranaSathi
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 📋 Navigation")
    page = st.radio(
        "Go to:", ["🔮 Demand Forecast & Reorder", "📊 Analytics Dashboard", "ℹ️ About"]
    )

    st.markdown("---")
    st.markdown("### 📈 Model Info")
    baseline_info = ""
    if "baseline_mae" in stats:
        baseline_info = f"""
**Baseline (7-Day Naive):**
  MAE: {stats['baseline_mae']:.3f} | RMSE: {stats['baseline_rmse']:.3f} | R²: {stats['baseline_r2']:.3f}
**Beats Baseline:** {'✅ Yes' if stats.get('beats_baseline', False) else '❌ No'}
"""
    st.info(f"""
**Daily Model:** {stats['best_model_name']}  
**Test R²:** {stats['test_r2']:.3f}  
**Test MAE:** {stats['test_mae']:.3f}  
**Test RMSE:** {stats['test_rmse']:.3f}  

{baseline_info}

**Weekly Model:** {stats.get('weekly_best_model_name', 'Random Forest')} (R²: {stats.get('weekly_test_r2', 0):.3f})  
**Stores:** {stats.get('n_stores', len(store_ids))}  
**Product Families:** {stats['n_sub_categories']}  
**Train Period:** Up to {stats['train_date_max'][:10]}  
**Test Period:** {stats['test_date_min'][:10]} to {stats['test_date_max'][:10]}
    """)

    st.markdown("---")
    st.caption("Built for BTech Final Year Project")
    st.markdown(
        f'<div class="note-box"><strong>Dataset:</strong> Trained on Store × Grocery Family × Date demand from <code>favorita_train.csv</code> ({stats.get("n_stores", len(store_ids))} stores, {stats["n_sub_categories"]} grocery product families).</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 🔮 Forecasting Method")
    forecast_method = st.radio(
        "Choose method:",
        [ml_method_label, stat_method_label],
        index=0,
        help=(
            f"{stats['best_model_name']} uses store ID, product family, calendar, lag, and rolling features "
            f"(Daily Test MAE: {stats['test_mae']:.2f}, R²: {stats['test_r2']:.3f}), beating the 7-day naive baseline "
            f"(MAE: {stats['baseline_mae']:.2f})."
        ),
    )
    st.markdown(
        f'<div class="note-box"><strong>Why {stats["best_model_name"]}?</strong><br>'
        f"Chronological validation across {stats.get('n_stores', len(store_ids))} stores and "
        f"{stats['n_sub_categories']} grocery families shows strong store- and product-specific signal "
        f"(R² = {stats['test_r2']:.3f}, MAE = {stats['test_mae']:.2f} vs baseline {stats['baseline_mae']:.2f}).</div>",
        unsafe_allow_html=True,
    )

# ============================================================
# PAGE 1: DEMAND FORECAST & REORDER
# ============================================================
if page == "🔮 Demand Forecast & Reorder":
    st.header("🔮 Store & Product-Family Demand Forecast & Reorder Calculation")

    st.markdown(
        """
    <div class="info-box">
        <strong>How it works:</strong> Select a store, grocery product family, and forecast date to get the predicted demand. 
        Enter your current stock for that store & product family and supplier lead time to calculate reorder quantities.
        Historical lag and rolling features are automatically retrieved per store and product family.
        Lead-time demand is calculated using recursive multi-day/weekly forecasting.
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Forecast type selector
    forecast_type = st.radio(
        "Forecast Type",
        ["Daily Forecasting", "Weekly Forecasting"],
        horizontal=True,
    )

    if forecast_type == "Daily Forecasting":
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📦 Store & Product Family Selection")

            selected_store = st.selectbox("Select Store ID", store_ids, index=0)

            # Product family selection
            subcat_names = subcat_map["Sub_Category_Name"].unique().tolist()
            selected_subcat = st.selectbox(
                "Select Product Family", subcat_names, index=0
            )

            # Get product family info
            subcat_info = subcat_map[
                subcat_map["Sub_Category_Name"] == selected_subcat
            ].iloc[0]
            subcat_encoded = int(subcat_info["Sub_Category_encoded"])
            category_encoded = int(subcat_info["Category_encoded"])
            category = category_map[
                category_map["Category_encoded"] == category_encoded
            ]["Category"].values[0]

            st.info(
                f"**Store:** #{selected_store}  \n"
                f"**Category:** {category}  \n"
                f"**Product Family Code:** {subcat_encoded}"
            )

            # Forecast date defaults to day after latest history date
            default_pred_date = history["Order Date"].max().date() + pd.Timedelta(days=1)
            pred_date = st.date_input(
                "Forecast Date",
                value=default_pred_date,
                help="Date for which to predict demand (defaults to next day after dataset history)",
            )

            # Category selection (for reference)
            categories = category_map["Category"].unique().tolist()
            st.selectbox(
                "Category (auto-filled)",
                categories,
                index=categories.index(category) if category in categories else 0,
                disabled=True,
            )

        with col2:
            st.subheader("📅 Forecast Context")

            # Calendar context display
            st.write(f"**Store ID:** Store #{selected_store}")
            st.write(f"**Day of Week:** {pred_date.strftime('%A')}")
            st.write(f"**Month:** {pred_date.strftime('%B')} ({pred_date.month})")
            st.write(f"**Quarter:** Q{(pred_date.month - 1) // 3 + 1}")
            st.write(f"**Week of Year:** {pred_date.isocalendar()[1]}")

            is_weekend = 1 if pred_date.weekday() >= 5 else 0
            is_month_end = 1 if pred_date.day >= 28 else 0
            st.write(f"**Weekend:** {'Yes' if is_weekend else 'No'}")
            st.write(f"**Month End:** {'Yes' if is_month_end else 'No'}")

        st.markdown("---")
        st.subheader("🏪 Inventory Inputs")

        col3, col4, col5 = st.columns(3)

        with col3:
            current_stock = st.number_input(
                "Current Combined Stock (units)",
                min_value=0,
                value=100,
                step=1,
                help="Total units currently in stock for this store and product family",
            )
        with col4:
            lead_time = st.number_input(
                "Supplier Lead Time (days)",
                min_value=1,
                max_value=30,
                value=7,
                step=1,
                help="Days between placing order and receiving goods",
            )
        with col5:
            safety_factor = st.select_slider(
                "Safety Stock Factor",
                options=[1.0, 1.1, 1.2, 1.3, 1.5, 2.0],
                value=1.2,
                help="1.0 = no safety stock, 1.2 = 20% buffer, 1.5 = 50% buffer. This is a configurable heuristic, not a statistically calculated service-level guarantee.",
            )

        # Clear previously displayed results if any forecasting input changes.
        daily_input_signature = (
            int(selected_store),
            selected_subcat,
            str(pred_date),
            int(current_stock),
            int(lead_time),
            float(safety_factor),
            forecast_method,
        )
        if st.session_state.get("_daily_input_signature") != daily_input_signature:
            st.session_state.pop("forecast", None)
            st.session_state["_daily_input_signature"] = daily_input_signature

        # Predict button
        if st.button(
            "🔮 Forecast Demand & Calculate Reorder",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Making prediction..."):
                subcat_mean_daily = subcat_daily_means.get(
                    (selected_store, selected_subcat),
                    history[history["Sub-Category"] == selected_subcat][
                        "Daily_Quantity"
                    ].mean(),
                )

                if forecast_method == stat_method_label:
                    stat_result = forecast_daily_statistical(
                        subcat_daily_mean=subcat_mean_daily,
                        current_stock=current_stock,
                        lead_time_days=lead_time,
                        safety_factor=safety_factor,
                    )

                    predicted_qty = stat_result["predicted_daily"]
                    daily_forecasts = stat_result["daily_forecasts"]
                    reorder = {
                        "lead_time_demand": stat_result["lead_time_demand"],
                        "safety_stock": stat_result["safety_stock"],
                        "reorder_point": stat_result["reorder_point"],
                        "suggested_order": stat_result["suggested_order"],
                        "days_of_stock": stat_result["days_of_stock"],
                    }
                    method_used = "Statistical Mean"
                    hist_quantities = None

                else:
                    hist_data = history[
                        (history["store_nbr"] == selected_store)
                        & (history["Sub-Category"] == selected_subcat)
                    ].sort_values("Order Date")
                    hist_quantities = hist_data[
                        hist_data["Order Date"] < pd.Timestamp(pred_date)
                    ]["Daily_Quantity"].values

                    forecast_result = recursive_forecast(
                        model=model,
                        feature_cols=feature_cols,
                        store_nbr=selected_store,
                        subcat_encoded=subcat_encoded,
                        category_encoded=category_encoded,
                        start_date=pred_date,
                        lead_time_days=lead_time,
                        historical_quantities=hist_quantities,
                    )

                    daily_forecasts = forecast_result["daily_forecasts"]
                    predicted_qty = round(float(daily_forecasts[0]), 2)
                    reorder = calculate_inventory_metrics(
                        horizon_forecasts=daily_forecasts,
                        current_stock=current_stock,
                        horizon_days=lead_time,
                        safety_factor=safety_factor,
                    )
                    method_used = f"ML Model ({stats['best_model_name']})"

                # Store in session state
                st.session_state["forecast"] = {
                    "store_nbr": int(selected_store),
                    "sub_category": selected_subcat,
                    "category": category,
                    "date": pred_date,
                    "predicted_qty": predicted_qty,
                    "daily_forecasts": daily_forecasts,
                    "reorder": reorder,
                    "current_stock": current_stock,
                    "lead_time": lead_time,
                    "safety_factor": safety_factor,
                    "method": method_used,
                    "subcat_mean": round(float(subcat_mean_daily), 2),
                    "hist_quantities": hist_quantities,
                }

                st.success("✅ Forecast complete! (%s)" % method_used)

        # Show results
        if "forecast" in st.session_state:
            fc = st.session_state["forecast"]
            reorder = fc["reorder"]

            st.markdown("---")
            st.header("📊 Forecast & Reorder Results")

            # Method indicator
            method = fc.get("method", f"ML Model ({stats['best_model_name']})")
            st.info(
                f"🔮 **Store #{fc['store_nbr']} — {fc['sub_category']}** | "
                f"**Method:** {method} | "
                f"Store-family mean daily demand: {fc.get('subcat_mean', 0):.2f} units/day"
            )

            # Key metrics row
            m1, m2, m3, m4 = st.columns(4)

            with m1:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{fc['predicted_qty']}</h3>
                    <p>Predicted Daily Demand (units)</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with m2:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{reorder['reorder_point']}</h3>
                    <p>Reorder Point</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with m3:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{reorder['suggested_order']}</h3>
                    <p>Suggested Order Quantity</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with m4:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{reorder['days_of_stock']}</h3>
                    <p>Days of Stock Remaining</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            # Alerts
            st.markdown("### 🚨 Stock Alert")

            if reorder["days_of_stock"] <= 3:
                st.markdown(
                    f"""
                <div class="alert-high">
                    <strong>🔴 CRITICAL:</strong> Only {reorder['days_of_stock']} days of stock left for <strong>{fc['sub_category']}</strong>! 
                    Place order immediately. Suggested order: <strong>{reorder['suggested_order']} units</strong>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            elif reorder["days_of_stock"] <= 7:
                st.markdown(
                    f"""
                <div class="alert-medium">
                    <strong>🟡 WARNING:</strong> Low stock ({reorder['days_of_stock']} days remaining) for <strong>{fc['sub_category']}</strong>. 
                    Consider ordering <strong>{reorder['suggested_order']} units</strong> soon.
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                <div class="alert-low">
                    <strong>🟢 HEALTHY:</strong> Stock is adequate ({reorder['days_of_stock']} days) for <strong>{fc['sub_category']}</strong>. 
                    No immediate action needed.
                </div>
                """,
                    unsafe_allow_html=True,
                )

            # Forecast details
            method = fc.get("method", f"ML Model ({stats['best_model_name']})")
            if method.startswith("Statistical"):
                st.markdown("### 📊 Daily Demand Forecast (Store-Family Mean)")
                st.caption(
                    f"Each day in the lead-time horizon is assigned the store-family "
                    f"historical mean ({fc.get('subcat_mean', 0):.2f} units/day)."
                )
            else:
                st.markdown("### 🔁 Recursive Multi-Day Forecast (Lead-Time Demand)")

            forecast_df = pd.DataFrame(
                {
                    "Day": [f"Day {i+1}" for i in range(len(fc["daily_forecasts"]))],
                    "Date": [
                        fc["date"] + pd.Timedelta(days=i)
                        for i in range(len(fc["daily_forecasts"]))
                    ],
                    "Predicted Daily Demand": [
                        f"{p:.1f}" for p in fc["daily_forecasts"]
                    ],
                }
            )
            st.dataframe(forecast_df, use_container_width=True)

            st.info(
                f"**Lead-Time Demand (Sum of {fc['lead_time']} daily forecasts): {reorder['lead_time_demand']:.1f} units**"
            )

            # Reorder breakdown
            st.markdown("### 📋 Reorder Calculation Breakdown")

            st.markdown(
                f"""
            <div class="note-box">
            <strong>Formulas:</strong><br>
            • Lead-Time Demand = {f"Mean × Lead Time ({fc['lead_time']} days)" if fc.get("method", "").startswith("Statistical") else f"Sum of recursive daily forecasts over {fc['lead_time']} days"}<br>
            • Safety Stock = Lead-Time Demand × (Safety Factor - 1) = {reorder['lead_time_demand']:.1f} × ({fc['safety_factor']} - 1) = {reorder['safety_stock']:.1f}<br>
            • Reorder Point = Lead-Time Demand + Safety Stock = {reorder['lead_time_demand']:.1f} + {reorder['safety_stock']:.1f} = {reorder['reorder_point']:.1f}<br>
            • Suggested Order (Whole Units) = ceil(max(0, Reorder Point - Current Stock)) = ceil(max(0, {reorder['reorder_point']:.1f} - {fc['current_stock']})) = {reorder['suggested_order']} units<br>
            <em>Note: Safety factor is a configurable heuristic, not a statistically calculated service-level guarantee. Safety stock is NOT added twice.</em>
            </div>
            """,
                unsafe_allow_html=True,
            )

            breakdown_df = pd.DataFrame(
                {
                    "Metric": [
                        "Predicted Daily Demand (Day 1)",
                        "Lead Time (days)",
                        "Lead Time Demand",
                        "Safety Stock",
                        "Reorder Point",
                        "Current Stock",
                        "Suggested Order (Whole Units)",
                    ],
                    "Value": [
                        f"{fc['predicted_qty']} units/day",
                        f"{fc['lead_time']} days",
                        f"{reorder['lead_time_demand']} units",
                        f"{reorder['safety_stock']} units",
                        f"{reorder['reorder_point']} units",
                        f"{fc['current_stock']} units",
                        f"{reorder['suggested_order']} units",
                    ],
                    "Formula": [
                        (
                            f"Store-family historical mean ({fc.get('subcat_mean', 0):.2f} units/day)"
                            if fc.get("method", "").startswith("Statistical")
                            else "Model prediction (Day 1)"
                        ),
                        "User input",
                        (
                            "Mean × Lead Time (days)"
                            if fc.get("method", "").startswith("Statistical")
                            else "Sum of recursive daily forecasts"
                        ),
                        "Lead Time Demand × (Safety Factor - 1)",
                        "Lead Time Demand + Safety Stock",
                        "User input",
                        "ceil(max(0, Reorder Point - Current Stock))",
                    ],
                }
            )
            st.table(breakdown_df)

            # Visualization
            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    name="Current Stock",
                    x=["Stock"],
                    y=[fc["current_stock"]],
                    marker_color="lightblue",
                    text=[f"{fc['current_stock']}"],
                    textposition="auto",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Reorder Point",
                    x=["Stock"],
                    y=[reorder["reorder_point"]],
                    marker_color="orange",
                    text=[f"{reorder['reorder_point']}"],
                    textposition="auto",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Suggested Order",
                    x=["Stock"],
                    y=[reorder["suggested_order"]],
                    marker_color="green",
                    text=[f"{reorder['suggested_order']}"],
                    textposition="auto",
                )
            )

            fig.update_layout(
                title=f'Inventory Levels for Store #{fc["store_nbr"]} — {fc["sub_category"]}',
                yaxis_title="Units",
                barmode="group",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Multi-day lead time note
            if fc.get("method", "").startswith("Statistical"):
                st.markdown(
                    """
                <div class="note-box">
                <strong>Statistical Mean Baseline:</strong> Uses the store- and product-family-specific
                historical mean as a constant baseline across the lead-time horizon.
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                <div class="note-box">
                <strong>Recursive Forecasting:</strong> The lead-time demand above is computed by recursively forecasting 
                each day in the lead-time horizon. Each day's prediction becomes part of the history for the next day's 
                lag and rolling features.
                </div>
                """,
                    unsafe_allow_html=True,
                )
    else:
        # ============================================================
        # WEEKLY FORECASTING SECTION
        # ============================================================
        st.header("📅 Weekly Demand Forecast & Reorder Calculation")

        st.markdown(
            """
        <div class="info-box">
            <strong>How it works:</strong> Select a store, grocery product family, and forecast start week to get the predicted weekly demand. 
            Enter your current combined stock for that store & product family and supplier lead time (in weeks) to calculate reorder quantities.
            Historical weekly lag and rolling features are automatically computed per store and product family.
            Lead-time demand is calculated using recursive weekly forecasting.
        </div>
        """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📦 Store & Product Family Selection")

            selected_store_w = st.selectbox(
                "Select Store ID", store_ids, index=0, key="weekly_store"
            )

            # Product family selection
            subcat_names = subcat_map["Sub_Category_Name"].unique().tolist()
            selected_subcat_w = st.selectbox(
                "Select Product Family", subcat_names, index=0, key="weekly_subcat"
            )

            # Get product family info
            subcat_info_w = subcat_map[
                subcat_map["Sub_Category_Name"] == selected_subcat_w
            ].iloc[0]
            subcat_encoded_w = int(subcat_info_w["Sub_Category_encoded"])
            category_encoded_w = int(subcat_info_w["Category_encoded"])
            category_w = category_map[
                category_map["Category_encoded"] == category_encoded_w
            ]["Category"].values[0]

            st.info(
                f"**Store:** #{selected_store_w}  \n"
                f"**Category:** {category_w}  \n"
                f"**Product Family Code:** {subcat_encoded_w}"
            )

            # Forecast start week defaults to Monday after latest complete week in history
            default_monday = (
                weekly_history["Week_Start"].max().date() + pd.Timedelta(days=7)
            )

            pred_week = st.date_input(
                "Forecast Start Week (Monday)",
                value=default_monday,
                help="Start of the forecast week (Monday)",
            )

        with col2:
            st.subheader("📅 Forecast Context")

            st.write(f"**Store ID:** Store #{selected_store_w}")
            st.write(
                f"**Week Start:** {pd.Timestamp(pred_week).strftime('%A, %B %d, %Y')}"
            )
            st.write(f"**Week of Year:** {pd.Timestamp(pred_week).isocalendar()[1]}")
            st.write(f"**Month:** {pd.Timestamp(pred_week).strftime('%B')}")
            st.write(f"**Quarter:** Q{(pd.Timestamp(pred_week).month - 1) // 3 + 1}")
            st.write(f"**Year:** {pd.Timestamp(pred_week).year}")

        st.markdown("---")
        st.subheader("🏪 Inventory Inputs")

        col3, col4, col5 = st.columns(3)

        with col3:
            current_stock_w = st.number_input(
                "Current Combined Stock (units)",
                min_value=0,
                value=100,
                step=1,
                help="Total units currently in stock for this store and product family",
                key="weekly_stock",
            )
        with col4:
            lead_time_w = st.number_input(
                "Supplier Lead Time (weeks)",
                min_value=1,
                max_value=52,
                value=4,
                step=1,
                help="Weeks between placing order and receiving goods",
                key="weekly_lead_time",
            )
        with col5:
            safety_factor_w = st.select_slider(
                "Safety Stock Factor",
                options=[1.0, 1.1, 1.2, 1.3, 1.5, 2.0],
                value=1.2,
                help="1.0 = no safety stock, 1.2 = 20% buffer, 1.5 = 50% buffer.",
                key="weekly_safety",
            )

        # Clear previously displayed weekly results if any forecasting input changes.
        weekly_input_signature = (
            int(selected_store_w),
            selected_subcat_w,
            str(pred_week),
            int(current_stock_w),
            int(lead_time_w),
            float(safety_factor_w),
            forecast_method,
        )
        if st.session_state.get("_weekly_input_signature") != weekly_input_signature:
            st.session_state.pop("forecast_weekly", None)
            st.session_state["_weekly_input_signature"] = weekly_input_signature

        # Predict button
        if st.button(
            "🔮 Forecast Weekly Demand & Calculate Reorder",
            type="primary",
            use_container_width=True,
            key="weekly_predict",
        ):
            with st.spinner("Making weekly prediction..."):
                subcat_mean_weekly = subcat_weekly_means.get(
                    (selected_store_w, selected_subcat_w),
                    weekly_history[weekly_history["Sub-Category"] == selected_subcat_w][
                        "Weekly_Quantity"
                    ].mean(),
                )

                if forecast_method == stat_method_label:
                    stat_result = forecast_weekly_statistical(
                        subcat_weekly_mean=subcat_mean_weekly,
                        current_stock=current_stock_w,
                        lead_time_weeks=lead_time_w,
                        safety_factor=safety_factor_w,
                    )

                    predicted_weekly_qty = stat_result["predicted_weekly"]
                    weekly_forecasts = stat_result["weekly_forecasts"]
                    reorder_w = {
                        "lead_time_demand": stat_result["total_demand"],
                        "safety_stock": stat_result["safety_stock"],
                        "reorder_point": stat_result["reorder_point"],
                        "suggested_order": stat_result["suggested_order"],
                        "days_of_stock": stat_result["days_of_stock"],
                    }
                    method_used = "Statistical Mean"
                    hist_quantities_w = None

                else:
                    subcat_weekly = weekly_history[
                        (weekly_history["store_nbr"] == selected_store_w)
                        & (weekly_history["Sub-Category"] == selected_subcat_w)
                    ].sort_values("Week_Start")

                    hist_quantities_w = subcat_weekly[
                        subcat_weekly["Week_Start"] < pd.Timestamp(pred_week)
                    ]["Weekly_Quantity"].values

                    forecast_result_w = recursive_weekly_forecast(
                        model=weekly_model,
                        feature_cols=weekly_feature_cols,
                        store_nbr=selected_store_w,
                        subcat_encoded=subcat_encoded_w,
                        category_encoded=category_encoded_w,
                        start_week=pred_week,
                        lead_time_weeks=lead_time_w,
                        weekly_quantities=hist_quantities_w,
                    )

                    weekly_forecasts = forecast_result_w["weekly_forecasts"]
                    predicted_weekly_qty = round(float(weekly_forecasts[0]), 2)
                    reorder_w = calculate_inventory_metrics(
                        horizon_forecasts=weekly_forecasts,
                        current_stock=current_stock_w,
                        horizon_days=int(lead_time_w) * 7,
                        safety_factor=safety_factor_w,
                    )
                    method_used = f"ML Model ({stats.get('weekly_best_model_name', stats['best_model_name'])})"

                # Store in session state
                st.session_state["forecast_weekly"] = {
                    "store_nbr": int(selected_store_w),
                    "sub_category": selected_subcat_w,
                    "category": category_w,
                    "week_start": pred_week,
                    "predicted_qty": predicted_weekly_qty,
                    "weekly_forecasts": weekly_forecasts,
                    "reorder": reorder_w,
                    "current_stock": current_stock_w,
                    "lead_time": lead_time_w,
                    "safety_factor": safety_factor_w,
                    "method": method_used,
                    "subcat_mean": round(float(subcat_mean_weekly), 2),
                    "hist_quantities": hist_quantities_w,
                }

                st.success("✅ Weekly forecast complete! (%s)" % method_used)

        # Show weekly results
        if "forecast_weekly" in st.session_state:
            fc = st.session_state["forecast_weekly"]
            reorder = fc["reorder"]

            st.markdown("---")
            st.header("📊 Weekly Forecast & Reorder Results")

            # Method indicator
            method = fc.get("method", f"ML Model ({stats.get('weekly_best_model_name', stats['best_model_name'])})")
            st.info(
                f"🔮 **Store #{fc['store_nbr']} — {fc['sub_category']}** | "
                f"**Method:** {method} | "
                f"Store-family mean weekly demand: {fc.get('subcat_mean', 0):.2f} units/week"
            )

            # Key metrics row
            m1, m2, m3, m4 = st.columns(4)

            with m1:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{fc['predicted_qty']}</h3>
                    <p>Predicted Weekly Demand (units/week)</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with m2:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{reorder['reorder_point']}</h3>
                    <p>Reorder Point</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with m3:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{reorder['suggested_order']}</h3>
                    <p>Suggested Order Quantity</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with m4:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <h3>{reorder['days_of_stock']}</h3>
                    <p>Days of Stock Remaining</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            # Alerts
            st.markdown("### 🚨 Stock Alert")

            if reorder["days_of_stock"] <= 3:
                st.markdown(
                    f"""
                <div class="alert-high">
                    <strong>🔴 CRITICAL:</strong> Only {reorder['days_of_stock']} days of stock left for <strong>{fc['sub_category']}</strong>! 
                    Place order immediately. Suggested order: <strong>{reorder['suggested_order']} units</strong>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            elif reorder["days_of_stock"] <= 7:
                st.markdown(
                    f"""
                <div class="alert-medium">
                    <strong>🟡 WARNING:</strong> Low stock ({reorder['days_of_stock']} days remaining) for <strong>{fc['sub_category']}</strong>. 
                    Consider ordering <strong>{reorder['suggested_order']} units</strong> soon.
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                <div class="alert-low">
                    <strong>🟢 HEALTHY:</strong> Stock is adequate ({reorder['days_of_stock']} days) for <strong>{fc['sub_category']}</strong>. 
                    No immediate action needed.
                </div>
                """,
                    unsafe_allow_html=True,
                )

            # Weekly forecast details
            method_w = fc.get("method", f"ML Model ({stats.get('weekly_best_model_name', stats['best_model_name'])})")
            if method_w.startswith("Statistical"):
                st.markdown("### 📊 Weekly Demand Forecast (Store-Family Mean)")
                st.caption(
                    f"Each week in the lead-time horizon is assigned the store-family "
                    f"historical weekly mean ({fc.get('subcat_mean', 0):.2f} units/week)."
                )
            else:
                st.markdown("### 🔁 Recursive Weekly Forecast (Lead-Time Demand)")

            forecast_df_w = pd.DataFrame(
                {
                    "Week": [f"Week {i+1}" for i in range(len(fc["weekly_forecasts"]))],
                    "Start Date": [
                        (fc["week_start"] + pd.Timedelta(weeks=i)).strftime("%Y-%m-%d")
                        for i in range(len(fc["weekly_forecasts"]))
                    ],
                    "Predicted Weekly Demand": [
                        f"{p:.1f}" for p in fc["weekly_forecasts"]
                    ],
                }
            )
            st.dataframe(forecast_df_w, use_container_width=True)

            st.info(
                f"**Lead-Time Demand (Sum of {fc['lead_time']} weekly forecasts): {reorder['lead_time_demand']:.1f} units**"
            )

            # Reorder breakdown
            st.markdown("### 📋 Weekly Reorder Calculation Breakdown")

            st.markdown(
                f"""
            <div class="note-box">
            <strong>Formulas:</strong><br>
            • Lead-Time Demand = {"Mean × Lead Time (" + str(fc['lead_time']) + " weeks)" if method_w.startswith("Statistical") else "Sum of recursive weekly forecasts over " + str(fc['lead_time']) + " weeks"}<br>
            • Safety Stock = Lead-Time Demand × (Safety Factor - 1) = {reorder['lead_time_demand']:.1f} × ({fc['safety_factor']} - 1) = {reorder['safety_stock']:.1f}<br>
            • Reorder Point = Lead-Time Demand + Safety Stock = {reorder['lead_time_demand']:.1f} + {reorder['safety_stock']:.1f} = {reorder['reorder_point']:.1f}<br>
            • Suggested Order (Whole Units) = ceil(max(0, Reorder Point - Current Stock)) = ceil(max(0, {reorder['reorder_point']:.1f} - {fc['current_stock']})) = {reorder['suggested_order']} units<br>
            <em>Note: Safety factor is a configurable heuristic, not a statistically calculated service-level guarantee. Safety stock is NOT added twice.</em>
            </div>
            """,
                unsafe_allow_html=True,
            )

            breakdown_df_w = pd.DataFrame(
                {
                    "Metric": [
                        "Predicted Weekly Demand (Week 1)",
                        "Lead Time (weeks)",
                        "Lead Time Demand",
                        "Safety Stock",
                        "Reorder Point",
                        "Current Stock",
                        "Suggested Order (Whole Units)",
                    ],
                    "Value": [
                        f"{fc['predicted_qty']} units/week",
                        f"{fc['lead_time']} weeks",
                        f"{reorder['lead_time_demand']} units",
                        f"{reorder['safety_stock']} units",
                        f"{reorder['reorder_point']} units",
                        f"{fc['current_stock']} units",
                        f"{reorder['suggested_order']} units",
                    ],
                    "Formula": [
                        (
                            f"Store-family historical weekly mean ({fc.get('subcat_mean', 0):.2f} units/week)"
                            if method_w.startswith("Statistical")
                            else "Model prediction (Week 1)"
                        ),
                        "User input",
                        (
                            "Mean × Lead Time (weeks)"
                            if method_w.startswith("Statistical")
                            else "Sum of recursive weekly forecasts"
                        ),
                        "Lead Time Demand × (Safety Factor - 1)",
                        "Lead Time Demand + Safety Stock",
                        "User input",
                        "ceil(max(0, Reorder Point - Current Stock))",
                    ],
                }
            )
            st.table(breakdown_df_w)

            # Visualization
            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    name="Current Stock",
                    x=["Stock"],
                    y=[fc["current_stock"]],
                    marker_color="lightblue",
                    text=[f"{fc['current_stock']}"],
                    textposition="auto",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Reorder Point",
                    x=["Stock"],
                    y=[reorder["reorder_point"]],
                    marker_color="orange",
                    text=[f"{reorder['reorder_point']}"],
                    textposition="auto",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Suggested Order",
                    x=["Stock"],
                    y=[reorder["suggested_order"]],
                    marker_color="green",
                    text=[f"{reorder['suggested_order']}"],
                    textposition="auto",
                )
            )

            fig.update_layout(
                title=f'Inventory Levels for Store #{fc["store_nbr"]} — {fc["sub_category"]} (Weekly)',
                yaxis_title="Units",
                barmode="group",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Recursive weekly forecasting note
            if fc.get("method", "").startswith("Statistical"):
                st.markdown(
                    """
                <div class="note-box">
                <strong>Statistical Mean Baseline:</strong> Uses the store- and product-family-specific
                historical weekly mean across the lead-time horizon.
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                <div class="note-box">
                <strong>Recursive Weekly Forecasting:</strong> The lead-time demand above is computed by recursively forecasting 
                each week in the lead-time horizon. Each week's prediction becomes part of the history for the next week's 
                lag and rolling features.
                </div>
                """,
                    unsafe_allow_html=True,
                )

# ============================================================
# PAGE 2: ANALYTICS DASHBOARD
# ============================================================
elif page == "📊 Analytics Dashboard":
    st.header("📊 Analytics Dashboard")

    st.markdown(
        """
    <div class="info-box">
        This dashboard shows the <code>favorita_train.csv</code> grocery demand aggregated by store, product family, and date.
        Both the daily and weekly ML models were trained on this aggregated data.
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Load aggregated store-family-date data for visualization
    @st.cache_data
    def load_aggregated_data():
        try:
            hist_path = os.path.join(MODELS_DIR, "daily_history.parquet")
            daily_full = pd.read_parquet(hist_path)
            daily_full["Order Date"] = pd.to_datetime(daily_full["Order Date"])
            daily_full = daily_full.rename(columns={"Category": "Category of Goods"})
            daily_full["had_sales"] = (daily_full["Daily_Quantity"] > 0).astype(int)
            return daily_full, daily_full
        except Exception:
            return None, None

    daily_full, raw_df = load_aggregated_data()

    if daily_full is not None:
        # Filters
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            stores_list = ["All"] + sorted(
                int(s) for s in daily_full["store_nbr"].unique()
            )
            store_filter = st.selectbox("Filter by Store ID", stores_list)

        with col2:
            categories = ["All"] + sorted(
                daily_full["Category of Goods"].unique().tolist()
            )
            cat_filter = st.selectbox("Filter by Category", categories)

        with col3:
            subcats = ["All"] + sorted(daily_full["Sub-Category"].unique().tolist())
            subcat_filter = st.selectbox("Filter by Product Family", subcats)

        with col4:
            date_range = st.date_input(
                "Date Range",
                value=(
                    daily_full["Order Date"].min().date(),
                    daily_full["Order Date"].max().date(),
                ),
                min_value=daily_full["Order Date"].min().date(),
                max_value=daily_full["Order Date"].max().date(),
            )

        # Apply filters
        filtered = daily_full.copy()
        if store_filter != "All":
            filtered = filtered[filtered["store_nbr"] == int(store_filter)]
        if cat_filter != "All":
            filtered = filtered[filtered["Category of Goods"] == cat_filter]
        if subcat_filter != "All":
            filtered = filtered[filtered["Sub-Category"] == subcat_filter]
        if len(date_range) == 2:
            filtered = filtered[
                (filtered["Order Date"].dt.date >= date_range[0])
                & (filtered["Order Date"].dt.date <= date_range[1])
            ]

        # KPIs
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)

        with kpi1:
            st.metric("Total Quantity", f"{filtered['Daily_Quantity'].sum():,.0f}")
        with kpi2:
            st.metric("Avg Daily Quantity", f"{filtered['Daily_Quantity'].mean():.1f}")
        with kpi3:
            st.metric("Days with Sales", f"{(filtered['Daily_Quantity'] > 0).sum():,}")
        with kpi4:
            zero_pct = (filtered["Daily_Quantity"] == 0).mean() * 100
            st.metric("Zero-Sale Days", f"{zero_pct:.1f}%")

        # Charts
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
            ["📈 Trends", "🏆 Product Families", "📅 Calendar", "🔍 Detail", "💰 Profit Intelligence", "⚠️ Anomaly Detection"]
        )

        with tab1:
            # Monthly trend
            filtered["YearMonth"] = filtered["Order Date"].dt.to_period("M")
            monthly = (
                filtered.groupby("YearMonth")["Daily_Quantity"].sum().reset_index()
            )
            monthly["YearMonth"] = monthly["YearMonth"].dt.to_timestamp()

            fig = px.line(
                monthly,
                x="YearMonth",
                y="Daily_Quantity",
                title="Monthly Total Quantity Trend",
                markers=True,
                labels={"Daily_Quantity": "Total Quantity", "YearMonth": "Month"},
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

            # Weekly pattern
            filtered["DayOfWeek"] = filtered["Order Date"].dt.dayofweek
            dow_map = {
                0: "Mon",
                1: "Tue",
                2: "Wed",
                3: "Thu",
                4: "Fri",
                5: "Sat",
                6: "Sun",
            }
            dow_qty = (
                filtered.groupby("DayOfWeek")["Daily_Quantity"].mean().reset_index()
            )
            dow_qty["Day"] = dow_qty["DayOfWeek"].map(dow_map)

            fig2 = px.bar(
                dow_qty,
                x="Day",
                y="Daily_Quantity",
                title="Average Daily Quantity by Day of Week",
                labels={"Daily_Quantity": "Avg Daily Quantity"},
            )
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)

        with tab2:
            # Top product families
            n_families = max(5, len(subcat_map))
            top_n = st.slider("Top N Product Families", 5, n_families, min(10, n_families))
            top_subcats = (
                filtered.groupby("Sub-Category")["Daily_Quantity"]
                .sum()
                .nlargest(top_n)
                .reset_index()
            )

            fig = px.bar(
                top_subcats,
                x="Daily_Quantity",
                y="Sub-Category",
                orientation="h",
                title=f"Top {top_n} Product Families by Total Quantity",
                labels={"Daily_Quantity": "Total Quantity", "Sub-Category": "Product Family"},
            )
            fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

            # Category totals
            cat_qty = (
                filtered.groupby("Category of Goods")["Daily_Quantity"]
                .sum()
                .reset_index()
            )
            fig2 = px.pie(
                cat_qty,
                values="Daily_Quantity",
                names="Category of Goods",
                title="Total Quantity by Category",
            )
            st.plotly_chart(fig2, use_container_width=True)

        with tab3:
            # Monthly seasonality
            filtered["Month"] = filtered["Order Date"].dt.month
            month_names = {
                1: "Jan",
                2: "Feb",
                3: "Mar",
                4: "Apr",
                5: "May",
                6: "Jun",
                7: "Jul",
                8: "Aug",
                9: "Sep",
                10: "Oct",
                11: "Nov",
                12: "Dec",
            }
            monthly_avg = (
                filtered.groupby("Month")["Daily_Quantity"].mean().reset_index()
            )
            monthly_avg["Month"] = monthly_avg["Month"].map(month_names)

            fig = px.line(
                monthly_avg,
                x="Month",
                y="Daily_Quantity",
                title="Average Daily Quantity by Month",
                markers=True,
                labels={"Daily_Quantity": "Avg Daily Quantity"},
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

            # Zero-sale rate by month
            zero_by_month = (
                filtered.groupby("Month")["Daily_Quantity"]
                .apply(lambda x: (x == 0).mean())
                .reset_index()
            )
            zero_by_month["Month"] = zero_by_month["Month"].map(month_names)

            fig2 = px.bar(
                zero_by_month,
                x="Month",
                y="Daily_Quantity",
                title="Zero-Sale Day Rate by Month",
                labels={"Daily_Quantity": "Zero-Sale Rate"},
            )
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)

        with tab4:
            # Product Family detail view
            if subcat_filter != "All":
                subcat_data = (
                    filtered[filtered["Sub-Category"] == subcat_filter]
                    .groupby("Order Date", as_index=False)["Daily_Quantity"]
                    .sum()
                    .sort_values("Order Date")
                )

                store_label = f"Store #{store_filter}" if store_filter != "All" else "All Stores"
                fig = px.line(
                    subcat_data,
                    x="Order Date",
                    y="Daily_Quantity",
                    title=f"Daily Quantity: {subcat_filter} ({store_label})",
                    labels={"Daily_Quantity": "Daily Quantity", "Order Date": "Date"},
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

                # Stats
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Avg Daily Qty", f"{subcat_data['Daily_Quantity'].mean():.1f}"
                    )
                with col2:
                    st.metric("Max Daily Qty", f"{subcat_data['Daily_Quantity'].max():,.1f}")
                with col3:
                    zero_days = (subcat_data["Daily_Quantity"] == 0).sum()
                    st.metric(
                        "Zero-Sale Days",
                        f"{zero_days} ({zero_days/len(subcat_data)*100:.1f}%)",
                    )
            else:
                st.info(
                    "Select a specific product family from the filter to see detailed time series."
                )

        # ============================================================
        # TAB 5: PROFIT INTELLIGENCE
        # ============================================================
        with tab5:
            st.subheader("💰 Profit Intelligence")
            st.caption("Analysis based on transaction-level Sales and Profit columns.")

            if "Sales" in raw_df.columns and "Profit" in raw_df.columns:
                # Apply same filters to raw_df
                raw_filtered = raw_df.copy()
                if cat_filter != "All":
                    raw_filtered = raw_filtered[raw_filtered["Category of Goods"] == cat_filter]
                if subcat_filter != "All":
                    raw_filtered = raw_filtered[raw_filtered["Sub-Category"] == subcat_filter]
                if len(date_range) == 2:
                    raw_filtered["Order Date"] = pd.to_datetime(raw_filtered["Order Date"])
                    raw_filtered = raw_filtered[
                        (raw_filtered["Order Date"].dt.date >= date_range[0])
                        & (raw_filtered["Order Date"].dt.date <= date_range[1])
                    ]

                # Overall KPIs
                total_sales = raw_filtered["Sales"].sum()
                total_profit = raw_filtered["Profit"].sum()
                profit_margin = (total_profit / total_sales * 100) if total_sales > 0 else 0
                avg_discount = raw_filtered["Discount"].mean() if "Discount" in raw_filtered.columns else 0

                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                with kpi1:
                    st.metric("Total Sales", f"₹{total_sales:,.0f}")
                with kpi2:
                    st.metric("Total Profit", f"₹{total_profit:,.0f}")
                with kpi3:
                    st.metric("Profit Margin", f"{profit_margin:.1f}%")
                with kpi4:
                    st.metric("Avg Discount", f"{avg_discount:.1f}%")

                st.markdown("---")

                # Category-wise profit analysis
                st.markdown("### 📊 Category-wise Profit Analysis")
                cat_profit = (
                    raw_filtered.groupby("Category of Goods")
                    .agg(Total_Sales=("Sales", "sum"), Total_Profit=("Profit", "sum"))
                    .reset_index()
                )
                cat_profit["Profit_Margin"] = (
                    cat_profit["Total_Profit"] / cat_profit["Total_Sales"] * 100
                ).round(1)
                cat_profit = cat_profit.sort_values("Profit_Margin", ascending=False)

                fig = px.bar(
                    cat_profit,
                    x="Category of Goods",
                    y="Profit_Margin",
                    color="Profit_Margin",
                    color_continuous_scale="RdYlGn",
                    title="Profit Margin by Category (%)",
                    text="Profit_Margin",
                    labels={"Profit_Margin": "Profit Margin (%)", "Category of Goods": "Category"},
                )
                fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig.update_layout(height=400, yaxis_title="Profit Margin (%)")
                st.plotly_chart(fig, use_container_width=True)

                # Sub-category profit table
                st.markdown("### 📋 Sub-Category Profit Details")
                subcat_profit = (
                    raw_filtered.groupby(["Category of Goods", "Sub-Category"])
                    .agg(Total_Sales=("Sales", "sum"), Total_Profit=("Profit", "sum"))
                    .reset_index()
                )
                subcat_profit["Profit_Margin"] = (
                    subcat_profit["Total_Profit"] / subcat_profit["Total_Sales"] * 100
                ).round(1)
                subcat_profit = subcat_profit.sort_values("Profit_Margin", ascending=False)

                # Highlight low margin sub-categories
                def highlight_low_margin(row):
                    if row["Profit_Margin"] < cat_profit["Profit_Margin"].quantile(0.25):
                        return ["background-color: #ffebee"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    subcat_profit.style.format({
                        "Total_Sales": "₹{:,.0f}",
                        "Total_Profit": "₹{:,.0f}",
                        "Profit_Margin": "{:.1f}%"
                    }).apply(highlight_low_margin, axis=1),
                    use_container_width=True,
                    height=400,
                )

                # Low margin warning
                low_margin_cats = cat_profit[cat_profit["Profit_Margin"] < cat_profit["Profit_Margin"].quantile(0.25)]
                if not low_margin_cats.empty:
                    st.warning(
                        f"⚠️ Categories with relatively low profit margins: "
                        f"{', '.join(low_margin_cats['Category of Goods'].tolist())}"
                    )
            else:
                st.info(
                    "💰 Profit Intelligence requires 'Sales' and 'Profit' columns in the dataset. "
                    "These columns are not available in the current data."
                )

        # ============================================================
        # TAB 6: SALES ANOMALY DETECTION
        # ============================================================
        with tab6:
            st.subheader("⚠️ Sales Anomaly Detection")
            st.caption("Z-score based detection of unusually high or low daily sales per Product Family.")

            # Aggregate across stores if Store Filter is All so each (Product Family, Order Date) has one point
            anomaly_data = (
                filtered.groupby(["Sub-Category", "Order Date"], as_index=False)["Daily_Quantity"]
                .sum()
            )

            # Compute Z-scores per product family
            anomalies = []
            for subcat in anomaly_data["Sub-Category"].unique():
                subcat_data = anomaly_data[anomaly_data["Sub-Category"] == subcat]
                qty = subcat_data["Daily_Quantity"]
                mean_qty = qty.mean()
                std_qty = qty.std()

                if std_qty > 0 and len(qty) > 1:
                    subcat_data = subcat_data.copy()
                    subcat_data["Z_Score"] = (qty - mean_qty) / std_qty
                    # Flag anomalies beyond 2 standard deviations
                    subcat_anomalies = subcat_data[subcat_data["Z_Score"].abs() > 2]
                    if not subcat_anomalies.empty:
                        anomalies.append(subcat_anomalies[["Sub-Category", "Order Date", "Daily_Quantity", "Z_Score"]])

            if anomalies:
                all_anomalies = pd.concat(anomalies, ignore_index=True)
                all_anomalies = all_anomalies.sort_values("Z_Score", key=abs, ascending=False)

                st.metric("Total Anomalies Detected", len(all_anomalies))

                st.markdown("### 📋 Detected Anomalies")
                st.dataframe(
                    all_anomalies.style.format({
                        "Daily_Quantity": "{:.0f}",
                        "Z_Score": "{:.2f}"
                    }).background_gradient(subset=["Z_Score"], cmap="RdYlBu_r"),
                    use_container_width=True,
                    height=400,
                )

                # Summary stats
                high_anomalies = all_anomalies[all_anomalies["Z_Score"] > 2]
                low_anomalies = all_anomalies[all_anomalies["Z_Score"] < -2]

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Unusually High Sales (Z > 2)", len(high_anomalies))
                with col2:
                    st.metric("Unusually Low Sales (Z < -2)", len(low_anomalies))

                st.info(
                    "ℹ️ Anomalies indicate unusual sales patterns relative to each product family's "
                    "historical mean and standard deviation. They do not confirm specific causes "
                    "(e.g., promotions, stockouts, data errors). Further investigation is recommended."
                )
            else:
                st.info(
                    "No anomalies detected (|Z-score| > 2) for the current filter selection. "
                    "This may occur if data has low variance or filters are too restrictive."
                )
    else:
        st.warning(
            "Aggregated history file not found. Please run `python src/train_models.py` first."
        )

# ============================================================
# PAGE 3: ABOUT
# ============================================================
elif page == "ℹ️ About":
    st.header("ℹ️ About KiranaSathi")

    # Get actual metrics from stats
    baseline_mae = stats.get("baseline_mae", 0)
    baseline_rmse = stats.get("baseline_rmse", 0)
    baseline_r2 = stats.get("baseline_r2", 0)
    beats_baseline = stats.get("beats_baseline", False)
    total_grid = stats.get("total_grid_rows", 0)
    train_rows = stats.get("train_rows_after_warmup", 0)
    test_rows = stats.get("test_rows", 0)
    zero_pct = stats.get("zero_sale_pct", 0)
    sales_pct = stats.get("sales_days_pct", 0)
    n_stores = stats.get("n_stores", 54)
    n_families = stats.get("n_sub_categories", 16)
    daily_comp = stats.get("daily_model_comparison", {})
    weekly_comp = stats.get("weekly_model_comparison", {})

    def fmt_row(comp_dict, model_name):
        m = comp_dict.get(model_name, {})
        if not m:
            return "~ | ~ | ~"
        return f"{m['r2']:.4f} | {m['mae']:.3f} | {m['rmse']:.3f}"

    st.markdown(f"""
    ## 🎯 Project Overview
    
    **KiranaSathi** is a machine learning-powered demand forecasting and reorder assistant 
    for retail inventory management. It predicts **daily and weekly demand per Store and Grocery Product Family** 
    and calculates optimal whole-unit reorder quantities considering supplier lead times and safety stock.
    
    ---
    
    ## 🔬 Technical Details
    
    ### Dataset
    - **Source:** `data/favorita_train.csv` (Corporación Favorita Grocery Sales)
    - **Granularity:** Individual Store (`store_nbr`, {n_stores} stores) × Grocery Product Family ({n_families} families) × Date
    - **Active Kirana Catalogue:** {', '.join(stats.get('sub_categories', []))}
    - **Data rows (aggregated store × grocery family × date):** {total_grid:,}
    - **Days with recorded sales:** {sales_pct:.2f}% | **Zero-sale days:** {zero_pct:.2f}%
    
    ### Feature Engineering
    - **Store & Product identifiers:** `store_nbr`, `Sub_Category_encoded`, `Category_encoded`
    - **Calendar features:** `Year`, `Month`, `Day`, `DayOfWeek`, `WeekOfYear`, `Quarter`, `IsWeekend`, `IsMonthEnd`
    - **Daily lag & rolling features (shifted by 1 to prevent leakage):** `Qty_Lag_1`, `Qty_Lag_7`, `Qty_Lag_14`, `Qty_Lag_28`, `Qty_Rolling_7_Mean/Std`, `Qty_Rolling_28_Mean/Std`
    - **Weekly lag & rolling features:** `Weekly_Lag_1/2/4/8`, `Weekly_Rolling_4_Mean`, `Weekly_Rolling_8_Mean`
    
    ### Daily Models Compared (Chronological Test Split: {stats['test_date_min'][:10]} to {stats['test_date_max'][:10]})
    | Model | Test R² | Test MAE | Test RMSE |
    |-------|---------|----------|-----------|
    | Baseline (7-Day Seasonal Naive) | {baseline_r2:.4f} | {baseline_mae:.3f} | {baseline_rmse:.3f} |
    | Linear Regression | {fmt_row(daily_comp, 'Linear Regression')} |
    | Decision Tree | {fmt_row(daily_comp, 'Decision Tree')} |
    | Random Forest | {fmt_row(daily_comp, 'Random Forest')} |
    
    **Selected Daily Model:** {stats['best_model_name']} ({'✅ Beats baseline' if beats_baseline else '❌ Does not beat baseline'})

    ### Weekly Models Compared
    | Model | Test R² | Test MAE | Test RMSE |
    |-------|---------|----------|-----------|
    | Baseline (1-Week Naive) | {stats.get('weekly_baseline_r2', 0):.4f} | {stats.get('weekly_baseline_mae', 0):.3f} | {stats.get('weekly_baseline_rmse', 0):.3f} |
    | Baseline (4-Week Rolling Mean) | {stats.get('weekly_rolling_baseline_r2', 0):.4f} | {stats.get('weekly_rolling_baseline_mae', 0):.3f} | {stats.get('weekly_rolling_baseline_rmse', 0):.3f} |
    | Linear Regression | {fmt_row(weekly_comp, 'Linear Regression')} |
    | Decision Tree | {fmt_row(weekly_comp, 'Decision Tree')} |
    | Random Forest | {fmt_row(weekly_comp, 'Random Forest')} |

    **Selected Weekly Model:** {stats.get('weekly_best_model_name', 'Random Forest')} ({'✅ Beats baseline' if stats.get('weekly_beats_baseline', False) else '❌ Does not beat baseline'})
    
    ### Validation Methodology
    - **Global chronological split:** Earliest 80% of dates for training, latest 20% for testing
    - **Warm-up exclusion:** First 28 daily periods (8 weekly periods) excluded per store-family series
    - **Training rows (daily):** {train_rows:,} | **Test rows (daily):** {test_rows:,}
    - **No leakage:** All lag and rolling features computed strictly from past observations
    
    ---
    
    ## 🚀 How to Use
    
    1. **Demand Forecast & Reorder** → Select Store ID, grocery product family, forecast date, stock & lead time → Get daily/weekly predictions + whole-unit reorder qty
    2. **Analytics Dashboard** → Explore demand trends, top grocery families, seasonal patterns, and sales anomalies
    
    ---
    
    ## ⚠️ Limitations & Assumptions
    
    - **Store & family granularity:** Forecasts aggregate sales at the Store × Product Family level rather than individual SKU barcodes
    - **Zero-sale days:** Treated as zero demand (includes store closures or pre-opening periods)
    - **Safety factor:** Configurable heuristic, not a statistically calculated service-level guarantee
    
    ---
    
    ## 📁 Project Structure
    ```
    KiranaSathi/
    ├── data/
    │   └── favorita_train.csv   # Training dataset
    ├── src/
    │   ├── forecasting.py       # Shared recursive forecasting & reorder logic
    │   └── train_models.py      # Reproducible training & validation pipeline
    ├── models/                  # Saved model artifacts
    └── streamlit_app/
        └── app.py               # This Streamlit app
    ```
    """)

# Footer
st.markdown("---")
st.markdown(
    """
<div style='text-align: center; color: #888;'>
    KiranaSathi v2.0 | Store & Grocery Family Demand Forecasting | Built using Streamlit
</div>
""",
    unsafe_allow_html=True,
)
