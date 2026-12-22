"""Train the no-show model on the public Kaggle medical appointments dataset.

Run from the repository root: python -m ml.train
"""

from __future__ import annotations

import json
import os
import urllib.request

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://raw.githubusercontent.com/ksatola/Medical-Appointments-No-Shows/master/noshowappointments-kagglev2-may-2016.csv"
DATA_PATH = "ml/noshowappointments.csv"
MODEL_PATH = "app/ml/no_show_pipeline.joblib"
METRICS_PATH = "ml/metrics.json"
NUMERIC = ["age", "days_until_appointment", "past_no_shows"]
CATEGORICAL = ["day_of_week"]
FEATURES = NUMERIC + CATEGORICAL


def load_raw() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        partial = DATA_PATH + ".part"
        urllib.request.urlretrieve(DATA_URL, partial)
        os.replace(partial, DATA_PATH)  # a broken download never looks complete
    return pd.read_csv(DATA_PATH)


def add_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build features using only what is known when the booking is made."""
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace("-", "_")
    df["no_show"] = df["no_show"].map({"Yes": 1, "No": 0})
    df["scheduledday"] = pd.to_datetime(df["scheduledday"]).dt.normalize()
    df["appointmentday"] = pd.to_datetime(df["appointmentday"]).dt.normalize()
    df["days_until_appointment"] = (df["appointmentday"] - df["scheduledday"]).dt.days
    df = df[(df["age"] >= 0) & (df["days_until_appointment"] >= 0)].copy()
    df["day_of_week"] = df["appointmentday"].dt.dayofweek

    # Misses whose appointment day is before the booking day. A miss that has
    # not happened yet at booking time must not count.
    misses = {p: g.sort_values() for p, g in df[df["no_show"] == 1].groupby("patientid")["appointmentday"]}
    df["past_no_shows"] = [
        int(misses[p].searchsorted(day, side="left")) if p in misses else 0
        for p, day in zip(df["patientid"], df["scheduledday"])
    ]
    return df[["scheduledday", "appointmentday", *FEATURES, "no_show"]].reset_index(drop=True)


def split_by_time(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test on the latest appointment days, so the past predicts the future."""
    cutoff = df["appointmentday"].quantile(1 - test_fraction, interpolation="higher")
    return df[df["appointmentday"] < cutoff], df[df["appointmentday"] >= cutoff]


def build(classifier) -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ])),
        ("clf", classifier),
    ])


def main() -> None:
    df = add_features(load_raw())
    train, test = split_by_time(df)
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=42),
    }
    results = {"always_base_rate": {
        "roc_auc": 0.5,
        "pr_auc": round(float(test["no_show"].mean()), 4),
        "brier": round(brier_score_loss(test["no_show"], [train["no_show"].mean()] * len(test)), 4),
    }}
    for name, clf in models.items():
        prob = build(clf).fit(train[FEATURES], train["no_show"]).predict_proba(test[FEATURES])[:, 1]
        results[name] = {
            "roc_auc": round(roc_auc_score(test["no_show"], prob), 4),
            "pr_auc": round(average_precision_score(test["no_show"], prob), 4),
            "brier": round(brier_score_loss(test["no_show"], prob), 4),
        }
    report = {
        "train_rows": len(train), "test_rows": len(test),
        "test_from": str(test["appointmentday"].min().date()),
        "test_no_show_rate": round(float(test["no_show"].mean()), 4), "results": results,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))
    joblib.dump(build(models["hist_gradient_boosting"]).fit(df[FEATURES], df["no_show"]), MODEL_PATH, compress=3)


if __name__ == "__main__":
    main()
