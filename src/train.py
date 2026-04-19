import pandas as pd
import os
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


def train_model(
    data_path="data/processed/processed_data.csv",
    model_dir="models/"
):
    os.makedirs(model_dir, exist_ok=True)

    df = pd.read_csv(data_path)

    X = df.drop(columns=["performance_label", "performance_score"])
    y = df["performance_label"]

    feature_names = X.columns.tolist()

    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(y)

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=600,
        max_depth=16,
        random_state=42,
        n_jobs=-1
    )

    xgb = XGBClassifier(
        n_estimators=700,
        max_depth=10,
        learning_rate=0.02,
        eval_metric="mlogloss",
        random_state=42
    )

    model = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb)],
        voting="soft",
        weights=[1, 2]
    )

    print("Training model...")
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, pred))

    joblib.dump(model, f"{model_dir}/best_model.pkl")
    joblib.dump(scaler, f"{model_dir}/scaler.pkl")
    joblib.dump(le, f"{model_dir}/target_le.pkl")
    joblib.dump(feature_names, f"{model_dir}/feature_names.pkl")

    with open(f"{model_dir}/metrics.json", "w") as f:
        json.dump({"accuracy": float(acc)}, f, indent=2)

    print("All files saved.")