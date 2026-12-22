from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).parent
DATA = ROOT / "data" / "telco_churn.csv"

NUMERIC = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling",
]

FEATURES = NUMERIC + CATEGORICAL


def load_data():
    data = pd.read_csv(DATA)

    data.columns = data.columns.str.replace(
        r"[^A-Za-z0-9]",
        "",
        regex=True,
    )

    data = data.rename(
        columns={
            "CustomerID": "customerID",
            "TenureMonths": "tenure",
            "ChurnLabel": "Churn",
        }
    )

    data["SeniorCitizen"] = data["SeniorCitizen"].replace(
        {
            "Yes": 1,
            "No": 0,
            "yes": 1,
            "no": 0,
        }
    )

    for column in NUMERIC:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data["Churn"] = (
        data["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "yes": 1,
                "no": 0,
                "1": 1,
                "0": 0,
            }
        )
    )

    return data.dropna(subset=["Churn"])


def make_model():
    numbers = Pipeline(
        [
            (
                "fill",
                SimpleImputer(strategy="median"),
            ),
            (
                "scale",
                StandardScaler(),
            ),
        ]
    )

    categories = Pipeline(
        [
            (
                "fill",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    preparation = ColumnTransformer(
        [
            (
                "numbers",
                numbers,
                NUMERIC,
            ),
            (
                "categories",
                categories,
                CATEGORICAL,
            ),
        ]
    )

    return Pipeline(
        [
            (
                "preparation",
                preparation,
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def main():
    data = load_data()

    X = data[FEATURES]
    y = data["Churn"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model = make_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = pd.DataFrame(
        [
            {
                "Accuracy": accuracy_score(
                    y_test,
                    predictions,
                ),
                "Precision": precision_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                "Recall": recall_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                "F1 Score": f1_score(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                "ROC-AUC": roc_auc_score(
                    y_test,
                    probabilities,
                ),
            }
        ]
    )

    evaluation = pd.DataFrame(
        {
            "actual": y_test,
            "predicted": predictions,
            "probability": probabilities,
        }
    )

    joblib.dump(
        model,
        ROOT / "model.pkl",
    )

    metrics.to_csv(
        ROOT / "metrics.csv",
        index=False,
    )

    evaluation.to_csv(
        ROOT / "evaluation.csv",
        index=False,
    )

    print(
        "Model trained successfully."
    )

    print(
        "Created model.pkl, metrics.csv, and evaluation.csv"
    )

    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()