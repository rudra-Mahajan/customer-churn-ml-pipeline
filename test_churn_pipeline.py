from churn_pipeline import make_synthetic_churn_data, train_and_evaluate
import pandas as pd


def test_churn_model_trains_and_scores_above_random():
    df = make_synthetic_churn_data(400)
    model, metrics = train_and_evaluate(df)
    assert metrics["roc_auc"] > 0.70
    high_risk = pd.DataFrame([{"tenure": 1, "monthly_spend": 140.0, "support_tickets": 6, "plan": "basic"}])
    low_risk = pd.DataFrame([{"tenure": 55, "monthly_spend": 45.0, "support_tickets": 0, "plan": "enterprise"}])
    assert model.predict_proba(high_risk)[0][1] > model.predict_proba(low_risk)[0][1]
