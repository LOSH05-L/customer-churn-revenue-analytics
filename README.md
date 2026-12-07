# Customer Churn & Revenue Analytics Engine

End-to-end **Data Science & Revenue Analytics** project combining SQL cohort analysis, statistical A/B testing, XGBoost/Scikit-learn churn prediction, SHAP explainability, and an interactive Streamlit executive dashboard.

## Architecture

- `src/data_generator.py` — Generates a 5,000-customer SaaS subscription dataset (`data/customers.csv`) with behavioral usage signals, support tickets, contract tiers, and randomized A/B retention offer assignments.
- `sql/cohort_retention_queries.sql` — Production SQL queries for MRR at risk, churn by contract type, support-ticket escalation impact, and A/B test cohort retention.
- `src/analytics.py` — Executes SQLite analytical queries and runs a two-proportion z-test for A/B retention lift with 95% confidence intervals.
- `src/train_model.py` — Trains a `ColumnTransformer` + XGBoost / Random Forest churn classifier with 5-fold stratified cross-validation (ROC-AUC, PR-AUC) and exports SHAP feature importance.
- `app.py` — Interactive Streamlit executive dashboard with KPI cards, cohort retention view, SHAP drivers, and single-customer churn risk scoring.
- `tests/test_analytics.py` — Automated unit tests for dataset schema, SQL aggregations, and A/B test calculations.

## Quickstart

```bash
pip install -r requirements.txt
python -m src.data_generator
python -m src.analytics
python -m src.train_model
streamlit run app.py
```
