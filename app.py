import json
import os
import pickle
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Churn & Revenue Analytics Engine", layout="wide")
st.title("Customer Churn & Revenue Analytics Engine")
st.caption("SQL Cohort Analytics • Statistical A/B Testing • XGBoost + SHAP Explainability")

if not os.path.exists("artifacts/churn_pipeline.pkl") or not os.path.exists("artifacts/analytics_summary.json"):
    with st.spinner("Initializing dataset, SQL analytics, and XGBoost + SHAP model..."):
        from src.data_generator import generate_customer_data
        from src.analytics import run_sql_analytics
        from src.train_model import train_and_evaluate
        os.makedirs("data", exist_ok=True)
        os.makedirs("artifacts", exist_ok=True)
        if not os.path.exists("data/customers.csv"):
            generate_customer_data().to_csv("data/customers.csv", index=False)
        summary = run_sql_analytics()
        with open("artifacts/analytics_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        train_and_evaluate()

with open("artifacts/analytics_summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)

kpis = summary["kpis"]
ab = summary["ab_z_test"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", f"{kpis['total_customers']:,}")
c2.metric("Overall Churn Rate", f"{kpis['overall_churn_pct']}%")
c3.metric("Lost MRR (Monthly)", f"${kpis['lost_mrr_usd']:,.2f}")
c4.metric("A/B Retention Lift", f"{ab['absolute_lift_pct']}%", f"p = {ab['p_value']}")

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Churn & Lost MRR by Contract Tier")
    df_contract = pd.DataFrame(summary["contract_summary"])
    fig = px.bar(df_contract, x="contract_type", y="churn_rate_pct", color="lost_mrr_usd", text="churn_rate_pct")
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Tenure Cohort Retention")
    df_cohort = pd.DataFrame(summary["tenure_cohorts"])
    fig2 = px.bar(df_cohort, x="tenure_cohort", y="retention_rate_pct", text="retention_rate_pct", range_y=[0, 100])
    fig2.update_traces(marker_color="#10b981")
    st.plotly_chart(fig2, use_container_width=True)

with open("artifacts/model_metrics.json", "r", encoding="utf-8") as f:
    m = json.load(f)
st.subheader(f"XGBoost Global SHAP Drivers (5-Fold ROC-AUC: {m['cv_roc_auc_mean']})")
df_shap = pd.DataFrame(m["shap_top_drivers"])
st.bar_chart(df_shap.set_index("feature")["mean_abs_shap"])

st.subheader("Single-Customer Churn Risk Simulator")
with open("artifacts/churn_pipeline.pkl", "rb") as f:
    pipe = pickle.load(f)
s1, s2, s3 = st.columns(3)
contract = s1.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
tenure = s2.slider("Tenure (Months)", 1, 72, 6)
tickets = s3.slider("Support Tickets", 0, 9, 3)
s4, s5, s6 = st.columns(3)
charges = s4.number_input("Monthly Charges ($)", 19.0, 149.0, 79.0)
drop = s5.slider("Usage Drop (%)", 0.0, 100.0, 42.0)
ab_grp = s6.selectbox("Retention Offer (A/B)", ["control", "treatment"])

row = pd.DataFrame([{
    "tenure_months": tenure,
    "monthly_charges": charges,
    "support_tickets": tickets,
    "usage_drop_pct": drop,
    "payment_failures": 0,
    "contract_type": contract,
    "ab_group": ab_grp,
}])
prob = float(pipe.predict_proba(row)[0, 1])
st.info(f"Predicted Churn Probability: **{prob:.1%}** ({'HIGH RISK' if prob >= 0.5 else 'LOW/MODERATE RISK'})")