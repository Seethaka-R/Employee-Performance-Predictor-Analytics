"""
predict.py
Predict one employee.
"""

import pandas as pd
import joblib


def predict_employee(data):

    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    target_le = joblib.load("models/target_le.pkl")

    df = pd.DataFrame([data])

    df["salary_per_year_exp"] = (
        df["salary"] / (df["years_experience"] + 1)
    )

    df["engagement_score"] = (
        df["satisfaction_score"] +
        df["peer_review_score"]
    ) / 2

    df["productivity_index"] = (
        df["projects_completed"] /
        (df["overtime_hours"] + 1)
    )

    df = df[feature_names]
    df = scaler.transform(df)

    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0]

    label = target_le.inverse_transform([pred])[0]

    return {
        "prediction": label,
        "confidence": round(max(proba) * 100, 2)
    }