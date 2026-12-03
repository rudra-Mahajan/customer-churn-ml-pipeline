"""Customer Churn ML Pipeline: synthetic dataset builder, preprocessing + LogisticRegression, and metrics."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_synthetic_churn_data(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 60, size=n)
    monthly_spend = rng.uniform(20, 160, size=n)
    support_tickets = rng.integers(0, 8, size=n)
    plan = rng.choice(["basic", "pro", "enterprise"], size=n, p=[0.5, 0.35, 0.15])
    logit = -1.2 + 0.35 * support_tickets - 0.04 * tenure + 0.012 * monthly_spend + np.where(plan == "basic", 0.7, -0.4)
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=n) < prob).astype(int)
    return pd.DataFrame({"tenure": tenure, "monthly_spend": monthly_spend, "support_tickets": support_tickets, "plan": plan, "churn": churn})


def train_and_evaluate(df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, float]]:
    X = df[["tenure", "monthly_spend", "support_tickets", "plan"]]
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["tenure", "monthly_spend", "support_tickets"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan"]),
        ]
    )
    clf = Pipeline([("prep", pre), ("model", LogisticRegression(max_iter=500))])
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
    }
    return clf, metrics
