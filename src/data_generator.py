import os
import numpy as np
import pandas as pd


def generate_customer_data(n_customers: int = 5000, seed: int = 42) -> pd.DataFrame:
  """Generates a realistic SaaS subscription dataset with churn & A/B signals."""
  rng = np.random.default_rng(seed)

  contract_types = rng.choice(
      ["Month-to-month", "One year", "Two year"],
      size=n_customers,
      p=[0.54, 0.26, 0.20],
  )
  tenure_months = np.where(
      contract_types == "Month-to-month",
      rng.integers(1, 28, size=n_customers),
      np.where(
          contract_types == "One year",
          rng.integers(6, 48, size=n_customers),
          rng.integers(18, 72, size=n_customers),
      ),
  )
  monthly_charges = np.round(
      rng.normal(loc=68.0, scale=24.0, size=n_customers).clip(19.0, 149.0), 2
  )
  support_tickets = rng.poisson(lam=1.6, size=n_customers).clip(0, 9)
  usage_drop_pct = np.round(
      rng.beta(a=2.0, b=5.0, size=n_customers) * 100.0, 1
  )
  payment_failures = rng.binomial(n=2, p=0.14, size=n_customers)
  ab_group = rng.choice(["control", "treatment"], size=n_customers, p=[0.5, 0.5])

  # Realistic log-odds churn mechanism
  logit = (
      -1.85
      + np.where(contract_types == "Month-to-month", 1.25, 0.0)
      + np.where(contract_types == "Two year", -0.95, 0.0)
      - 0.035 * tenure_months
      + 0.38 * support_tickets
      + 0.028 * usage_drop_pct
      + 0.65 * payment_failures
      + 0.008 * (monthly_charges - 65.0)
      + np.where(ab_group == "treatment", -0.42, 0.0)
  )
  churn_prob = 1.0 / (1.0 + np.exp(-logit))
  churned = rng.binomial(n=1, p=churn_prob)

  df = pd.DataFrame({
      "customer_id": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
      "contract_type": contract_types,
      "tenure_months": tenure_months,
      "monthly_charges": monthly_charges,
      "support_tickets": support_tickets,
      "usage_drop_pct": usage_drop_pct,
      "payment_failures": payment_failures,
      "ab_group": ab_group,
      "churned": churned,
  })
  return df


if __name__ == "__main__":
  os.makedirs("data", exist_ok=True)
  df = generate_customer_data()
  out_path = os.path.join("data", "customers.csv")
  df.to_csv(out_path, index=False)
  print(f"Generated {len(df)} rows -> {out_path} (churn rate: {df['churned'].mean():.2%})")
