"""
Interactive Streamlit Dashboard for Uplift Marketing Budget Optimization.
Translates causal ML predictions into actionable financial decisions.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Page Configuration
st.set_page_config(page_title="Uplift Budget Optimizer", layout="wide", page_icon="🎯")

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = PROJECT_ROOT / "results" / "test_predictions.csv"
DECILE_PATH = PROJECT_ROOT / "results" / "uplift_decile_report.csv"
IMPORTANCE_PATH = PROJECT_ROOT / "results" / "feature_importance.csv"

# Load Data
@st.cache_data
def load_data():
    preds = pd.read_csv(PREDICTIONS_PATH)
    deciles = pd.read_csv(DECILE_PATH)
    importance = pd.read_csv(IMPORTANCE_PATH)
    return preds, deciles, importance

try:
    preds, deciles, importance = load_data()
except FileNotFoundError:
    st.error("Data not found. Please run `python scripts/run_pipeline.py` first.")
    st.stop()

# --- SIDEBAR: BUSINESS PARAMETERS ---
st.sidebar.header("📊 Campaign Parameters")
budget = st.sidebar.slider("Total Marketing Budget ($)", min_value=1000, max_value=100000, value=20000, step=1000)
cost_per_contact = st.sidebar.number_input("Cost per Contact ($)", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
revenue_per_conversion = st.sidebar.number_input("Revenue per Conversion ($)", min_value=10.0, max_value=500.0, value=50.0, step=5.0)

# --- CALCULATIONS ---
# Sort by predicted uplift (CATE) descending
preds_sorted = preds.sort_values(by='predicted_uplift', ascending=False).reset_index(drop=True)

# Calculate cumulative metrics across the entire sorted population
n_people = np.arange(1, len(preds_sorted) + 1)
cum_cost = n_people * cost_per_contact
# Expected incremental conversions is the sum of predicted uplifts
cum_incremental_conv = preds_sorted['predicted_uplift'].cumsum()
cum_revenue = cum_incremental_conv * revenue_per_conversion
cum_profit = cum_revenue - cum_cost

# Apply budget constraint
budget_mask = cum_cost <= budget
targeted_df = preds_sorted[budget_mask]

# Calculate final KPIs based on the budget constraint
n_targeted = len(targeted_df)
expected_conv = targeted_df['predicted_uplift'].sum()
expected_revenue = expected_conv * revenue_per_conversion
total_cost = n_targeted * cost_per_contact
expected_profit = expected_revenue - total_cost
roi = (expected_profit / total_cost * 100) if total_cost > 0 else 0

# --- MAIN UI ---
st.title("🎯 Uplift Marketing Budget Optimizer")
st.markdown("Optimize your campaign spend by targeting only the **'Persuadables'** identified by our Causal Machine Learning model. Adjust the parameters in the sidebar to see real-time ROI projections.")

# KPI Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Target Audience Size", f"{n_targeted:,} / {len(preds):,}")
col2.metric("Expected Incremental Conversions", f"{expected_conv:,.0f}")
col3.metric("Expected Profit", f"${expected_profit:,.2f}")
col4.metric("ROI", f"{roi:.1f}%")

st.divider()

# Visualizations
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Cumulative Profit vs. Audience Size")
    fig_profit = go.Figure()
    fig_profit.add_trace(go.Scatter(x=n_people, y=cum_profit, mode='lines', name='Cumulative Profit', fill='tozeroy', line_color='#1f77b4'))
    fig_profit.add_vline(x=n_targeted, line_dash="dash", line_color="red", annotation_text=f"Budget Limit ({n_targeted:,} users)")
    fig_profit.update_layout(xaxis_title="Number of Customers Targeted", yaxis_title="Cumulative Profit ($)", height=400)
    st.plotly_chart(fig_profit, use_container_width=True)

with col_right:
    st.subheader("Conversion Rate by Decile")
    # Reverse deciles for visual clarity (Decile 1 = Highest Uplift)
    deciles_viz = deciles.copy()
    deciles_viz['decile'] = 10 - deciles_viz['decile'] 
    deciles_viz = deciles_viz.sort_values('decile')
    
    fig_decile = go.Figure()
    fig_decile.add_trace(go.Bar(x=deciles_viz['decile'], y=deciles_viz['treat_conv'], name='Treatment Group', marker_color='#2ca02c'))
    fig_decile.add_trace(go.Bar(x=deciles_viz['decile'], y=deciles_viz['ctrl_conv'], name='Control Group', marker_color='#d62728'))
    fig_decile.update_layout(barmode='group', xaxis_title="Decile (1 = Highest Predicted Uplift)", yaxis_title="Conversion Rate", height=400)
    st.plotly_chart(fig_decile, use_container_width=True)

# Feature Importance
st.subheader("Model Drivers: What makes a customer 'Persuadable'?")
fig_imp = px.bar(
    importance.head(10), 
    x='importance', 
    y='feature', 
    orientation='h', 
    title="Top 10 Features Driving Uplift (CATE)",
    color='importance',
    color_continuous_scale='Blues'
)
fig_imp.update_layout(height=400, showlegend=False)
st.plotly_chart(fig_imp, use_container_width=True)

# Methodology Expander
with st.expander("ℹ️ Methodology & Business Context"):
    st.markdown("""
    **How this engine works:**
    1. **Propensity vs. Uplift:** Standard models predict *who will buy*. Uplift models predict *who will buy BECAUSE of the intervention*. 
    2. **The Segments:** By modeling the delta, we avoid wasting money on 'Sure Things' (who buy anyway) and alienating 'Sleeping Dogs' (who get annoyed by emails). We exclusively target 'Persuadables'.
    3. **The Algorithm:** We used a T-Learner (XGBoost) to estimate the Conditional Average Treatment Effect (CATE) for each individual.
    4. **Optimization:** We rank customers by their predicted uplift and target them in descending order until your specific budget is exhausted, maximizing incremental ROI.
    """)