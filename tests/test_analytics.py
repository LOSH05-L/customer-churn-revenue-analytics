import os
import tempfile
import unittest
from src.analytics import run_sql_analytics, two_proportion_z_test
from src.data_generator import generate_customer_data


class TestChurnAnalytics(unittest.TestCase):
  def test_data_schema_and_bounds(self):
    df = generate_customer_data(n_customers=400, seed=7)
    self.assertEqual(len(df), 400)
    self.assertTrue({"customer_id", "contract_type", "churned", "ab_group"}.issubset(df.columns))
    self.assertTrue(df["churned"].isin([0, 1]).all())

  def test_ab_z_test_structure(self):
    df = generate_customer_data(n_customers=1000, seed=42)
    res = two_proportion_z_test(df)
    self.assertIn("z_stat", res)
    self.assertIn("p_value", res)
    self.assertGreaterEqual(res["p_value"], 0.0)
    self.assertLessEqual(res["p_value"], 1.0)

  def test_sql_pipeline_end_to_end(self):
    df = generate_customer_data(n_customers=300, seed=9)
    with tempfile.TemporaryDirectory() as tmp:
      csv_path = os.path.join(tmp, "customers.csv")
      df.to_csv(csv_path, index=False)
      summary = run_sql_analytics(csv_path=csv_path, sql_path="sql/cohort_retention_queries.sql")
      self.assertEqual(summary["kpis"]["total_customers"], 300)
      self.assertEqual(len(summary["contract_summary"]), 3)


if __name__ == "__main__":
  unittest.main()
