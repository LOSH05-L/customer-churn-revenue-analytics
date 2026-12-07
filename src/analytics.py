import json
import math
import os
import sqlite3
import pandas as pd


def two_proportion_z_test(df: pd.DataFrame) -> dict:
  """Computes A/B retention lift, z-statistic, and two-tailed p-value."""
  ctrl = df[df["ab_group"] == "control"]["churned"]
  trt = df[df["ab_group"] == "treatment"]["churned"]

  n1, n2 = len(ctrl), len(trt)
  p1, p2 = float(ctrl.mean()), float(trt.mean())
  p_pool = (ctrl.sum() + trt.sum()) / (n1 + n2)
  se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
  z_stat = (p2 - p1) / se if se > 0 else 0.0
  p_value = math.erfc(abs(z_stat) / math.sqrt(2.0))

  return {
      "control_n": int(n1),
      "treatment_n": int(n2),
      "control_churn_pct": round(p1 * 100.0, 2),
      "treatment_churn_pct": round(p2 * 100.0, 2),
      "absolute_lift_pct": round((p2 - p1) * 100.0, 2),
      "z_stat": round(z_stat, 3),
      "p_value": round(p_value, 6),
      "statistically_significant_95": bool(p_value < 0.05),
  }


def run_sql_analytics(csv_path: str = "data/customers.csv", sql_path: str = "sql/cohort_retention_queries.sql") -> dict:
  """Loads CSV into SQLite, executes analytical queries, and computes A/B metrics."""
  df = pd.read_csv(csv_path)
  conn = sqlite3.connect(":memory:")
  df.to_sql("customers", conn, index=False, if_exists="replace")

  raw_sql = open(sql_path, "r", encoding="utf-8").read()
  statements = [s.strip() for s in raw_sql.split(";") if s.strip()]

  results = {
      "contract_summary": pd.read_sql_query(statements[0], conn).to_dict(orient="records"),
      "ticket_escalation": pd.read_sql_query(statements[1], conn).to_dict(orient="records"),
      "tenure_cohorts": pd.read_sql_query(statements[2], conn).to_dict(orient="records"),
      "ab_summary_sql": pd.read_sql_query(statements[3], conn).to_dict(orient="records"),
      "ab_z_test": two_proportion_z_test(df),
      "kpis": {
          "total_customers": int(len(df)),
          "overall_churn_pct": round(float(df["churned"].mean()) * 100.0, 2),
          "total_mrr_usd": round(float(df["monthly_charges"].sum()), 2),
          "lost_mrr_usd": round(float(df.loc[df["churned"] == 1, "monthly_charges"].sum()), 2),
      },
  }
  conn.close()
  return results


if __name__ == "__main__":
  os.makedirs("artifacts", exist_ok=True)
  summary = run_sql_analytics()
  with open(os.path.join("artifacts", "analytics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
  print("Analytics KPIs:", json.dumps(summary["kpis"], indent=2))
  print("A/B Test:", json.dumps(summary["ab_z_test"], indent=2))
