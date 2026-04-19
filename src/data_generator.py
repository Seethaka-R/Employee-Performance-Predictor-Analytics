"""
data_generator.py
High-signal synthetic HR dataset tuned for ML performance.
"""

import numpy as np
import pandas as pd
import os


def generate_employee_data(n=1000, seed=42):
    np.random.seed(seed)

    departments = [
        "Engineering", "Sales", "HR",
        "Marketing", "Finance", "Operations"
    ]

    genders = ["Male", "Female", "Non-Binary"]

    df = pd.DataFrame({
        "employee_id": [f"EMP{str(i).zfill(4)}" for i in range(1, n + 1)],
        "age": np.random.randint(22, 60, n),
        "gender": np.random.choice(genders, n, p=[0.5, 0.45, 0.05]),
        "department": np.random.choice(departments, n),
        "years_experience": np.random.randint(0, 35, n),
        "salary": np.random.randint(30000, 120000, n),
        "training_hours": np.random.randint(0, 100, n),
        "attendance_rate": np.round(np.random.uniform(0.70, 1.00, n), 2),
        "overtime_hours": np.random.randint(0, 160, n),
        "satisfaction_score": np.round(np.random.uniform(1.0, 5.0, n), 1),
        "projects_completed": np.random.randint(1, 30, n),
        "peer_review_score": np.round(np.random.uniform(1.0, 5.0, n), 1),
        "manager_rating": np.round(np.random.uniform(1.0, 5.0, n), 1),
    })

    dept_bonus = {
        "Engineering": 0.18,
        "Sales": 0.14,
        "HR": 0.06,
        "Marketing": 0.10,
        "Finance": 0.15,
        "Operations": 0.08
    }

    df["dept_bonus"] = df["department"].map(dept_bonus)

    score = (
        0.34 * df["manager_rating"] +
        0.26 * df["peer_review_score"] +
        0.18 * df["satisfaction_score"] +
        0.12 * (df["attendance_rate"] * 5) +
        0.10 * (df["training_hours"] / 20) +
        0.10 * (df["projects_completed"] / 6) +
        0.08 * (df["years_experience"] / 8) +
        df["dept_bonus"] -
        0.10 * (df["overtime_hours"] / 40)
    )

    # Lower noise = clearer learnable patterns
    score += np.random.normal(0, 0.08, n)

    df["performance_score"] = np.clip(score, 1.0, 5.0)

    df["performance_label"] = pd.qcut(
        df["performance_score"],
        q=3,
        labels=["Low", "Medium", "High"]
    )

    for col in [
        "training_hours",
        "satisfaction_score",
        "peer_review_score"
    ]:
        mask = np.random.choice([True, False], n, p=[0.02, 0.98])
        df.loc[mask, col] = np.nan

    df.drop(columns=["dept_bonus"], inplace=True)

    return df


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)

    df = generate_employee_data()
    df.to_csv("data/raw/employee_data.csv", index=False)

    print("✅ Dataset generated")
    print(df["performance_label"].value_counts())