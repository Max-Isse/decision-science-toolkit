"""
Interactive Streamlit Dashboard for Probabilistic Forecasting & Inventory Optimization.
Translates time-series predictions into financial inventory strategies.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from scipy import stats

# Page Configuration
st.set_page_config(page_title="Inventory & Forecast Optimizer", layout="wide", page_icon="📦")

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Load Data
@st.cache_data
def load_data():
    try:
        train_actuals = pd.read_csv(RESULTS_DIR / "forecast_train_actuals.csv", parse_dates=['date'])
        test_results = pd.read_csv(RESULTS_DIR / "forecast_test_results.csv", parse_dates=['date'])
        prophet_comp = pd.read_csv(RESULTS_DIR / "prophet_components.csv", parse_dates=['ds'])
        importance = pd.read_csv(RESULTS_DIR / "forecast_feature_importance.csv")
        return train_actuals, test_results, prophet_comp, importance
    except FileNotFoundError:
        st.error("Data not found. Please run `python scripts/run_forecasting_pipeline.py` first.")
        st.stop()

train_actuals, test_results, prophet_comp, importance = load_data()

# --- MAIN UI ---
st.title("📦 Probabilistic Forecast & Inventory Optimizer")
st.markdown("Move beyond point forecasts. This tool visualizes demand uncertainty and optimizes inventory levels based on the financial trade-off between holding costs and stockout penalties.")

# Tabs
tab1, tab2, tab3 = st.tabs(["📈 Probabilistic Forecast", "🔍 Demand Drivers", "💰 Inventory Optimizer"])

# ================= TAB 1: FORECAST =================
with tab1:
    st.subheader("Actuals vs. Probabilistic Forecast (Last 90 Days)")
    st.markdown("The shaded area represents our **90% Prediction Interval**. We are 90% confident actual demand will fall within this band.")
    
    # Combine train and test for a continuous timeline
    # Show last 60 days of train + 30 days of test
    recent_train = train_actuals.tail(60)
    
    fig = go.Figure()
    
    # Train Actuals
    fig.add_trace(go.Scatter(
        x=recent_train['date'], y=recent_train['demand'], 
        mode='lines', name='Historical Actuals', line=dict(color='black', width=2)
    ))
    
    # Test Prediction Interval (Shaded)
    fig.add_trace(go.Scatter(
        x=test_results['date'].tolist() + test_results['date'].tolist()[::-1],
        y=test_results['upper_bound'].tolist() + test_results['lower_bound'].tolist()[::-1],
        fill='toself', fillcolor='rgba(68, 68, 255, 0.2)', 
        line=dict(color='rgba(255,255,255,0)'), name='90% Prediction Interval'
    ))
    
    # Test Point Forecast
    fig.add_trace(go.Scatter(
        x=test_results['date'], y=test_results['point_forecast'], 
        mode='lines', name='Point Forecast (Median)', line=dict(color='blue', width=2, dash='dash')
    ))
    
    # Test Actuals
    fig.add_trace(go.Scatter(
        x=test_results['date'], y=test_results['actual'], 
        mode='lines+markers', name='Test Actuals', line=dict(color='red', width=2), marker=dict(size=6)
    ))
    
    fig.update_layout(
        xaxis_title="Date", yaxis_title="Daily Demand (Units)", 
        height=500, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    coverage = ((test_results['actual'] >= test_results['lower_bound']) & 
                (test_results['actual'] <= test_results['upper_bound'])).mean()
    col1.metric("90% Interval Coverage", f"{coverage*100:.1f}%")
    col2.metric("Test RMSE", f"{np.sqrt(((test_results['actual'] - test_results['point_forecast'])**2).mean()):.1f}")
    col3.metric("Avg Daily Demand", f"{test_results['actual'].mean():.0f}")

# ================= TAB 2: DRIVERS =================
with tab2:
    st.subheader("Time Series Decomposition (Prophet)")
    st.markdown("Understanding *why* demand fluctuates. We decompose the signal into underlying Trend, Yearly Seasonality, and Weekly Seasonality.")
    
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=prophet_comp['ds'], y=prophet_comp['trend'], mode='lines', name='Underlying Trend', line=dict(color='green')))
    fig_trend.update_layout(title="Long-Term Trend", height=250)
    st.plotly_chart(fig_trend, use_container_width=True)
    
    col_left, col_right = st.columns(2)
    with col_left:
        fig_year = go.Figure()
        fig_year.add_trace(go.Scatter(x=prophet_comp['ds'], y=prophet_comp['yearly'], mode='lines', name='Yearly Seasonality', line=dict(color='purple')))
        fig_year.update_layout(title="Yearly Seasonality (Holiday Peaks)", height=300)
        st.plotly_chart(fig_year, use_container_width=True)
        
    with col_right:
        fig_week = go.Figure()
        fig_week.add_trace(go.Scatter(x=prophet_comp['ds'], y=prophet_comp['weekly'], mode='lines', name='Weekly Seasonality', line=dict(color='orange')))
        fig_week.update_layout(title="Weekly Seasonality (Weekend Dips)", height=300)
        st.plotly_chart(fig_week, use_container_width=True)
        
    st.subheader("Machine Learning Feature Importance (LightGBM)")
    st.markdown("Which variables actually drive daily demand shocks?")
    fig_imp = px.bar(importance.head(10), x='importance', y='feature', orientation='h', 
                     title="Top 10 Drivers of Demand Volatility", color='importance', color_continuous_scale='Viridis')
    fig_imp.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)

# ================= TAB 3: OPTIMIZER =================
with tab3:
    st.subheader("Inventory Cost Simulator (The Newsvendor Model)")
    st.markdown("A point forecast is useless for inventory. If you stock the exact forecast, you will stock out 50% of the time. Use the sliders below to define your business costs and find the **Optimal Order Quantity**.")
    
    col1, col2 = st.columns(2)
    with col1:
        holding_cost = st.number_input("Holding Cost per Unit ($)", min_value=0.1, max_value=10.0, value=1.0, step=0.1, help="Cost to store one unsold unit (e.g., warehousing, depreciation).")
    with col2:
        stockout_cost = st.number_input("Stockout Cost per Unit ($)", min_value=1.0, max_value=50.0, value=10.0, step=1.0, help="Cost of missing a sale (e.g., lost margin, expedited shipping, lost goodwill).")
        
    # Calculate Critical Ratio (Service Level)
    critical_ratio = stockout_cost / (stockout_cost + holding_cost)
    st.metric("Optimal Target Service Level (Critical Ratio)", f"{critical_ratio*100:.1f}%")
    st.info(f"💡 **Interpretation:** To maximize profit, you should hold enough inventory to satisfy demand {critical_ratio*100:.1f}% of the time.")
    
    # Calculate Safety Stock based on empirical forecast errors
    # Errors = Actual - Point Forecast. Positive error means we under-forecast (stockout).
    errors = test_results['actual'] - test_results['point_forecast']
    
    # The safety stock needed is the quantile of the error distribution corresponding to the critical ratio
    safety_stock = np.percentile(errors, critical_ratio * 100)
    
    # Total Order Quantity = Point Forecast + Safety Stock
    # For simplicity, we use the average point forecast for the 30-day period
    avg_point_forecast = test_results['point_forecast'].mean()
    optimal_order_qty = avg_point_forecast + safety_stock
    
    # Calculate costs for the 30-day test period using this strategy
    daily_orders = test_results['point_forecast'] + safety_stock
    daily_holding = np.maximum(0, daily_orders - test_results['actual']) * holding_cost
    daily_stockout = np.maximum(0, test_results['actual'] - daily_orders) * stockout_cost
    
    total_holding = daily_holding.sum()
    total_stockout = daily_stockout.sum()
    total_cost = total_holding + total_stockout
    
    # Compare to a naive strategy (just ordering the point forecast)
    naive_orders = test_results['point_forecast']
    naive_holding = np.maximum(0, naive_orders - test_results['actual']) * holding_cost
    naive_stockout = np.maximum(0, test_results['actual'] - naive_orders) * stockout_cost
    naive_total_cost = naive_holding.sum() + naive_stockout.sum()
    
    st.divider()
    st.subheader("30-Day Financial Impact (Test Period)")
    
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Optimal Daily Order Qty", f"{optimal_order_qty:,.0f} Units")
    col_b.metric("Total Cost (Optimized)", f"${total_cost:,.2f}")
    col_c.metric("Savings vs. Naive Forecast", f"${naive_total_cost - total_cost:,.2f}", delta=f"{((naive_total_cost - total_cost)/naive_total_cost)*100:.1f}%")
    
    # Cost Breakdown Chart
    fig_costs = go.Figure()
    fig_costs.add_trace(go.Bar(x=['Holding Cost', 'Stockout Cost'], y=[total_holding, total_stockout], 
                               marker_color=['#1f77b4', '#d62728'], name='Optimized Strategy'))
    fig_costs.update_layout(barmode='group', title="Cost Breakdown: Optimized Strategy vs. Naive", height=400, yaxis_title="Total Cost ($)")
    st.plotly_chart(fig_costs, use_container_width=True)
    
    st.markdown(f"""
    **The Strategy:** 
    By utilizing the probabilistic error distribution from our LightGBM model, we calculated that you need to hold **{safety_stock:,.0f} units of Safety Stock** on top of your baseline forecast. 
    This achieves your target service level of **{critical_ratio*100:.1f}%**, balancing the risk of dead stock against the risk of lost sales, ultimately saving the business **${naive_total_cost - total_cost:,.2f}** over a 30-day period compared to just ordering the point forecast.
    """)

# Methodology Expander
with st.expander("ℹ️ Methodology & Business Context"):
    st.markdown("""
    **How this engine works:**
    1. **Probabilistic Forecasting:** We don't just predict a single number. We use Quantile Regression (LightGBM) to predict the 5th, 50th, and 95th percentiles of demand, creating a 90% prediction interval.
    2. **Inferential Decomposition:** We use Prophet to decompose the time series, allowing business users to understand the underlying trend and seasonal drivers.
    3. **The Newsvendor Model:** We map the statistical prediction intervals to financial outcomes. By calculating the Critical Ratio (Stockout Cost / (Stockout Cost + Holding Cost)), we find the exact mathematical "sweet spot" for inventory levels that maximizes expected profit.
    """)