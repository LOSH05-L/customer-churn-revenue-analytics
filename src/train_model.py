import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import shap
from xgboost import XGBClassifier

NUM_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "usage_drop_pct",
    "payment_failures",
]
CAT_FEATURES = ["contract_type", "ab_group"]


def train_and_evaluate(csv_path: str = "data/customers.csv") -> dict:
  df = pd.read_csv(csv_path)
  X = df[NUM_FEATURES + CAT_FEATURES]
  y = df["churned"].values

  preprocessor = ColumnTransformer(
      transformers=[
          ("num", StandardScaler(), NUM_FEATURES),
          ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_FEATURES),
      ]
  )

  clf = XGBClassifier(
      n_estimators=220,
      max_depth=4,
      learning_rate=0.06,
      subsample=0.85,
      colsample_bytree=0.85,
      eval_metric="logloss",
      random_state=42,
  )

  pipe = Pipeline([("prep", preprocessor), ("model", clf)])

  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  roc_scores, pr_scores = [], []
  for train_idx, val_idx in skf.split(X, y):
    pipe.fit(X.iloc[train_idx], y[train_idx])
    probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
    roc_scores.append(roc_auc_score(y[val_idx], probs))
    pr_scores.append(average_precision_score(y[val_idx], probs))

  # Fit final pipeline on full dataset and compute SHAP global importance
  pipe.fit(X, y)
  X_trans = pipe.named_steps["prep"].transform(X)
  feat_names = pipe.named_steps["prep"].get_feature_names_out()
  explainer = shap.TreeExplainer(pipe.named_steps["model"])
  shap_vals = explainer.shap_values(X_trans[:500])
  mean_abs_shap = np.abs(shap_vals).mean(axis=0)
  shap_importance = sorted(
      [
          {"feature": name.replace("num__", "").replace("cat__", ""), "mean_abs_shap": round(float(val), 4)}
          for name, val in zip(feat_names, mean_abs_shap)
      ],
      key=lambda d: d["mean_abs_shap"],
      reverse=True,
  )

  os.makedirs("artifacts", exist_ok=True)
  with open(os.path.join("artifacts", "churn_pipeline.pkl"), "wb") as f:
    pickle.dump(pipe, f)

  metrics = {
      "cv_roc_auc_mean": round(float(np.mean(roc_scores)), 4),
      "cv_roc_auc_std": round(float(np.std(roc_scores)), 4),
      "cv_pr_auc_mean": round(float(np.mean(pr_scores)), 4),
      "shap_top_drivers": shap_importance[:8],
  }
  with open(os.path.join("artifacts", "model_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
  return metrics


if __name__ == "__main__":
  res = train_and_evaluate()
  print("Model Metrics:", json.dumps(res, indent=2))
