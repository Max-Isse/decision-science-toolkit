"""
Interactive Streamlit Dashboard for Survival Analysis & Churn Prediction.
Translates time-to-event models into actionable retention strategies.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from lifelines import KaplanMeierFitter, CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

# Page Configuration
st.set_page_config(page_title="Survival & Churn Analyzer", layout="wide", page_icon="⏳")

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_survival_churn.csv"

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

# Train Models (Cached for performance)
@st.cache_resource
def train_models(df):
    # Prepare data
    df_model = pd.get_dummies(df, columns=['tier'], drop_first=False)
    df_model['is_annual_contract'] = df_model['is_annual_contract'].astype(int)
    feature_cols = [c for c in df_model.columns if c not in ['duration_days', 'churned', 'true_raw_churn_time']]
    
    y_sksurv = Surv.from_dataframe('churned', 'duration_days', df_model)
    X_sksurv = df_model[feature_cols]
    
    # 1. Inferential: Cox Proportional Hazards
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df_model[['duration_days', 'churned'] + feature_cols], duration_col='duration_days', event_col='churned')
    
    # 2. Predictive: Random Survival Forest
    rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, random_state=42)
    rsf.fit(X_sksurv, y_sksurv)
    
    # 3. Baseline: Kaplan-Meier
    kmf = KaplanMeierFitter()
    kmf.fit(df_model['duration_days'], df_model['churned'])
    
    return cph, rsf, kmf, feature_cols

df = load_data()
cph, rsf, kmf, feature_cols = train_models(df)

# --- SIDEBAR: CUSTOMER SIMULATOR ---
st.sidebar.header("⏳ Customer Lifespan Simulator")
st.sidebar.markdown("Adjust the features of a hypothetical customer to see how it impacts their predicted survival curve.")

tier = st.sidebar.selectbox("Subscription Tier", ['Basic', 'Pro', 'Enterprise'])
monthly_active_hours = st.sidebar.slider("Monthly Active Hours", 0, 150, 20)
support_tickets = st.sidebar.slider("Support Tickets (30d)", 0, 10, 1)
days_since_login = st.sidebar.slider("Days Since Last Login", 0, 60, 5)
is_annual = st.sidebar.checkbox("Annual Contract?", value=False)

# Construct input dataframe for the custom customer
input_data = {
    'tier': [tier],
    'monthly_active_hours': [monthly_active_hours],
    'support_tickets_30d': [support_tickets],
    'days_since_last_login': [days_since_login],
    'is_annual_contract': [int(is_annual)]
}
input_df = pd.DataFrame(input_data)
input_df = pd.get_dummies(input_df, columns=['tier'], drop_first=False)

# Align columns with training data (handle missing dummy columns)
for col in feature_cols:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[feature_cols]

# Predict Survival Curve for the custom customer
surv_funcs = rsf.predict_survival_function(input_df)
times = rsf.is_event_time_
# Evaluate the step function at the trained time points
surv_probs = surv_funcs[0](times)

# Calculate Median Survival Time for this specific customer
# Median is the time where survival probability drops below 0.5
if surv_probs[-1] < 0.5:
    median_surv = times[np.searchsorted(1 - surv_probs, 0.5)]
else:
    median_surv = np.inf # They survive past our observation window

# --- MAIN UI ---
st.title("⏳ Survival & Churn Analyzer")
st.markdown("Predict not just *if* a customer will churn, but exactly *when*. Use the simulator to test retention interventions and view population-level risk drivers.")

# KPI Metrics
col1, col2, col3 = st.columns(3)
col1.metric("Predicted Median Survival", f"{median_surv:.0f} Days" if median_surv != np.inf else "> 365 Days")

# Find closest time index for 30 and 90 days
idx_30 = np.searchsorted(times, 30)
idx_90 = np.searchsorted(times, 90)
prob_30 = surv_probs[idx_30] if idx_30 < len(surv_probs) else 0
prob_90 = surv_probs[idx_90] if idx_90 < len(surv_probs) else 0

col2.metric("30-Day Survival Prob", f"{prob_30*100:.1f}%")
col3.metric("90-Day Survival Prob", f"{prob_90*100:.1f}%")

st.divider()

# Tabs for Simulator vs Population Insights
tab1, tab2 = st.tabs(["📈 Customer Simulator", "📊 Population Insights"])

with tab1:
    st.subheader("Individual Survival Curve")
    fig_cust = go.Figure()
    fig_cust.add_trace(go.Scatter(x=times, y=surv_probs, mode='lines', name='Simulated Customer', line=dict(color='red', width=3)))
    
    # Add population median for comparison
    pop_median = kmf.median_survival_time_
    fig_cust.add_vline(x=pop_median, line_dash="dash", line_color="blue", annotation_text=f"Population Median ({pop_median:.0f}d)")
    
    fig_cust.update_layout(
        xaxis_title="Days Since Onboarding", 
        yaxis_title="Probability of Retention", 
        height=450, 
        yaxis_range=[0, 1.05]
    )
    st.plotly_chart(fig_cust, use_container_width=True)
    
    st.info("💡 **Insight:** Watch how the red curve shifts when you increase 'Days Since Last Login' or 'Support Tickets' in the sidebar. This tells the Customer Success team exactly when to intervene!")

with tab2:
    st.subheader("Overall Population Survival (Kaplan-Meier)")
    fig_km = go.Figure()
    fig_km.add_trace(go.Scatter(
        x=kmf.survival_function_.index, 
        y=kmf.survival_function_.KM_estimate, 
        mode='lines', 
        name='Overall Survival', 
        line=dict(color='green', width=2),
        fill='tozeroy',
        fillcolor='rgba(0, 128, 0, 0.1)'
    ))
    fig_km.update_layout(
        xaxis_title="Days Since Onboarding", 
        yaxis_title="Probability of Retention", 
        height=400, 
        yaxis_range=[0, 1.05]
    )
    st.plotly_chart(fig_km, use_container_width=True)
    
    st.subheader("Churn Risk Drivers (Hazard Ratios)")
    st.markdown("A Hazard Ratio > 1 **increases** churn risk. A ratio < 1 **decreases** it. The black dashed line is the baseline (1.0).")
    
    cox_summary = cph.summary[['exp(coef)']].reset_index()
    cox_summary.columns = ['Feature', 'Hazard Ratio']
    cox_summary = cox_summary.sort_values(by='Hazard Ratio', ascending=True)
    
    fig_hr = px.bar(
        cox_summary, 
        x='Hazard Ratio', 
        y='Feature', 
        orientation='h', 
        color='Hazard Ratio', 
        color_continuous_scale='RdYlGn_r',
        range_color=[0, max(2.5, cox_summary['Hazard Ratio'].max() * 1.1)]
    )
    fig_hr.add_vline(x=1.0, line_dash="dash", line_color="black", annotation_text="Baseline Risk")
    fig_hr.update_layout(height=500, showlegend=False, xaxis_title="Hazard Ratio (Multiplicative Effect on Churn Risk)")
    st.plotly_chart(fig_hr, use_container_width=True)

# Methodology Expander
with st.expander("ℹ️ Methodology & Business Context"):
    st.markdown("""
    **How this engine works:**
    1. **Survival vs. Classification:** Instead of a binary "Will they churn?", we model the *time-to-event*. This properly handles censored data (customers who haven't churned *yet*).
    2. **Inferential (Cox PH):** Gives us Hazard Ratios to understand the *magnitude* and *direction* of risk factors (e.g., "Enterprise tier reduces churn hazard by 60%").
    3. **Predictive (Random Survival Forest):** Predicts the full survival curve $S(t)$ for individual customers, allowing for personalized intervention timing.
    4. **Business Action:** If a customer's curve drops sharply at Day 14, trigger an automated check-in email on Day 10. Don't wait until Day 30.
    """)