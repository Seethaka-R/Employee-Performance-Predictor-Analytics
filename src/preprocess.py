"""
preprocess.py
Encoding, imputation, scaling.
"""

import pandas as pd
import joblib
import os

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer


def load_data(path="data/raw/employee_data.csv"):
    return pd.read_csv(path)


def preprocess(df, artifact_dir="models/"):
    os.makedirs(artifact_dir, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    df = df.copy()

    df.drop(columns=["employee_id"], inplace=True)

    # categorical encoders
    for col in ["gender", "department"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        joblib.dump(le, f"{artifact_dir}/le_{col}.pkl")

    # target encoder
    target_le = LabelEncoder()
    df["performance_label"] = target_le.fit_transform(
        df["performance_label"].astype(str)
    )
    joblib.dump(target_le, f"{artifact_dir}/target_le.pkl")

    # impute
    num_cols = df.columns.drop("performance_label")
    imputer = SimpleImputer(strategy="median")
    df[num_cols] = imputer.fit_transform(df[num_cols])
    joblib.dump(imputer, f"{artifact_dir}/imputer.pkl")

    # feature engineering
    df["salary_per_year_exp"] = df["salary"] / (
        df["years_experience"] + 1
    )
    df["engagement_score"] = (
        df["satisfaction_score"] +
        df["peer_review_score"]
    ) / 2

    df["productivity_index"] = (
        df["projects_completed"] /
        (df["overtime_hours"] + 1)
    )

    feature_cols = [c for c in df.columns if c != "performance_label"]

    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    joblib.dump(scaler, f"{artifact_dir}/scaler.pkl")
    joblib.dump(feature_cols, f"{artifact_dir}/feature_names.pkl")

    df.to_csv("data/processed/processed_data.csv", index=False)

    print("✅ Preprocessing complete")
    return df


if __name__ == "__main__":
    raw = load_data()
    preprocess(raw)