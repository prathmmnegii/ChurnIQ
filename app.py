from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).parent

DATA = ROOT / "data" / "telco_churn.csv"
MODEL = ROOT / "model.pkl"
METRICS = ROOT / "metrics.csv"
EVALUATION = ROOT / "evaluation.csv"


def clean_columns(data):
    data.columns = data.columns.str.replace(
        r"[^A-Za-z0-9]",
        "",
        regex=True,
    )

    return data.rename(
        columns={
            "CustomerID": "customerID",
            "TenureMonths": "tenure",
            "ChurnLabel": "Churn",
        }
    )


def readable(name):
    return (
        name.replace("numbers__", "")
        .replace("categories__", "")
        .replace("_", " ")
    )


def risk(probability):
    if probability >= 0.60:
        return "High risk", "🔴"

    if probability >= 0.30:
        return "Medium risk", "🟠"

    return "Low risk", "🟢"


def local_explanation(model, customer):
    try:
        import shap

        preparation = model.named_steps["preparation"]
        classifier = model.named_steps["model"]

        transformed = preparation.transform(customer)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        background = np.zeros(
            (1, transformed.shape[1])
        )

        explainer = shap.LinearExplainer(
            classifier,
            background,
        )

        values = explainer.shap_values(
            transformed
        )[0]

        names = preparation.get_feature_names_out()

        return pd.DataFrame(
            {
                "Feature": [
                    readable(name)
                    for name in names
                ],
                "Contribution": values,
            }
        ).sort_values(
            "Contribution",
            key=lambda values: values.abs(),
            ascending=False,
        )

    except Exception as error:
        st.warning(
            f"SHAP explanation unavailable: {error}"
        )

        return None


def show_prediction(model, customer):
    probability = model.predict_proba(
        customer
    )[0, 1]

    label, icon = risk(probability)

    first, second, third = st.columns(3)

    first.metric(
        "Churn probability",
        f"{probability:.1%}",
    )

    second.metric(
        "Risk level",
        f"{icon} {label}",
    )

    third.metric(
        "Model status",
        "Ready",
    )

    if label == "High risk":
        st.error(
            "This customer may need immediate retention attention."
        )

    elif label == "Medium risk":
        st.warning(
            "This customer shows some signs of possible churn."
        )

    else:
        st.success(
            "This customer currently shows a lower churn risk."
        )

    explanation = local_explanation(
        model,
        customer,
    )

    if explanation is not None:
        st.subheader(
            "Why did the model make this prediction?"
        )

        st.write(
            "Positive values increase churn risk. "
            "Negative values reduce it."
        )

        top = explanation.head(10).sort_values(
            "Contribution"
        )

        st.bar_chart(
            top.set_index(
                "Feature"
            )["Contribution"]
        )


def show_evaluation():
    if not EVALUATION.exists():
        return

    data = pd.read_csv(EVALUATION)

    actual = data["actual"]
    predicted = data["predicted"]

    st.subheader("Confusion matrix")

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    )

    st.dataframe(
        pd.DataFrame(
            matrix,
            index=[
                "Actual retained",
                "Actual churned",
            ],
            columns=[
                "Predicted retained",
                "Predicted churned",
            ],
        ),
        use_container_width=True,
    )

    st.caption(
        "The matrix shows how many retained and churned customers "
        "were classified correctly or incorrectly."
    )


st.set_page_config(
    page_title="ChurnIQ",
    page_icon="📊",
    layout="wide",
)


st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(
            135deg,
            #08111f 0%,
            #111827 55%,
            #172554 100%
        );
        color: #e5e7eb;
    }

    [data-testid="stHeader"] {
        background: rgba(0, 0, 0, 0);
    }

    [data-testid="stSidebar"] {
        background: #0b1324;
    }

    h1, h2, h3 {
        color: #f8fafc !important;
        font-family: "Segoe UI", Arial, sans-serif;
        letter-spacing: -0.02em;
    }

    p, label, [data-testid="stMarkdownContainer"] {
        color: #cbd5e1;
        font-family: "Segoe UI", Arial, sans-serif;
    }

    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18);
    }

    [data-testid="stForm"] {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 24px;
    }

    .stButton > button {
        background: #38bdf8;
        color: #082f49;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.6rem 1.2rem;
    }

    .stButton > button:hover {
        background: #7dd3fc;
        color: #082f49;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("ChurnIQ")

st.caption(
    "A simple, explainable customer churn prediction project"
)


model = (
    joblib.load(MODEL)
    if MODEL.exists()
    else None
)


overview, prediction, explanation = st.tabs(
    [
        "Overview",
        "Predict churn",
        "Explain the model",
    ]
)


with overview:
    st.subheader("Project overview")

    st.write(
        "ChurnIQ estimates the likelihood that a telecom "
        "customer will leave based on their contract, services, "
        "tenure, and charges."
    )

    if DATA.exists():
        data = clean_columns(
            pd.read_csv(DATA)
        )

        st.metric(
            "Total customers",
            f"{len(data):,}",
        )

        if "Churn" in data.columns:
            churn = (
                data["Churn"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            st.metric(
                "Churn rate",
                f"{churn.eq('yes').mean():.1%}",
            )

            st.bar_chart(
                churn.value_counts()
            )


with prediction:
    st.subheader("Enter customer details")

    with st.form("customer_form"):
        first, second = st.columns(2)

        with first:
            tenure = st.number_input(
                "Tenure in months",
                min_value=0,
                value=12,
            )

            monthly = st.number_input(
                "Monthly charges",
                min_value=0.0,
                value=70.0,
            )

            total = st.number_input(
                "Total charges",
                min_value=0.0,
                value=840.0,
            )

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year",
                ],
            )

            internet = st.selectbox(
                "Internet service",
                [
                    "DSL",
                    "Fiber optic",
                    "No",
                ],
            )

        with second:
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

            support = st.selectbox(
                "Tech support",
                [
                    "Yes",
                    "No",
                ],
            )

        submitted = st.form_submit_button(
            "Predict churn",
            type="primary",
        )

    if submitted and model is not None:
        customer = pd.DataFrame(
            [
                {
                    "tenure": tenure,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                    "Contract": contract,
                    "InternetService": internet,
                    "PaymentMethod": payment,
                    "TechSupport": support,
                }
            ]
        )

        show_prediction(
            model,
            customer,
        )

    elif model is None:
        st.info(
            "Run train_model.py before making predictions."
        )


with explanation:
    st.subheader("Global feature importance")

    if model is not None:
        preparation = model.named_steps["preparation"]
        classifier = model.named_steps["model"]
        names = preparation.get_feature_names_out()

        importance = pd.DataFrame(
            {
                "Feature": [
                    readable(name)
                    for name in names
                ],
                "Importance": abs(
                    classifier.coef_[0]
                ),
            }
        ).sort_values(
            "Importance",
            ascending=False,
        )

        st.bar_chart(
            importance.head(10)
            .sort_values("Importance")
            .set_index("Feature")["Importance"]
        )

    if METRICS.exists():
        st.subheader("Model performance")

        st.dataframe(
            pd.read_csv(METRICS),
            hide_index=True,
            use_container_width=True,
        )

    show_evaluation()