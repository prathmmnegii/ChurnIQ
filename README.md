# ChurnIQ

## Explainable Telecom Customer Churn Prediction

ChurnIQ is a minimal Streamlit application that predicts whether a telecom customer is likely to churn and explains the prediction using SHAP.

## Features

- Customer churn probability prediction
- Low, medium, and high risk classification
- Global feature importance
- Individual SHAP explanation
- Confusion matrix
- Accuracy, precision, recall, F1-score, and ROC-AUC metrics
- Simple browser-based interface
- Dark themed user interface

## Machine-learning workflow

1. Load the IBM Telco Customer Churn dataset.
2. Clean numerical and categorical columns.
3. Impute missing values.
4. Scale numerical features.
5. Encode categorical features.
6. Train a Logistic Regression classifier.
7. Evaluate the model using a stratified train-test split.
8. Explain predictions using SHAP.

## Features used by the model

### Numerical features

- tenure
- MonthlyCharges
- TotalCharges

### Categorical features

- Contract
- InternetService
- PaymentMethod
- TechSupport

## Project structure

    ChurnIQ/
    ├── app.py
    ├── train_model.py
    ├── requirements.txt
    ├── README.md
    ├── data/
    │   └── telco_churn.csv
    ├── model.pkl
    ├── metrics.csv
    └── evaluation.csv

## Setup

Place the dataset at:

    data/telco_churn.csv

Install dependencies:

    pip install -r requirements.txt

Train the model:

    python train_model.py

Start the application:

    streamlit run app.py

The application normally opens at:

    http://localhost:8501

## Explanation of the model

ChurnIQ uses Logistic Regression because it is simple, fast, and suitable for explaining binary classification.

The model returns a probability:

- Below 30%: Low risk
- 30% to below 60%: Medium risk
- 60% or higher: High risk

These thresholds are demonstration values and should be validated before business use.

SHAP explanations show how individual features influence a prediction. Positive values increase predicted churn risk, while negative values reduce it. SHAP explains model behaviour and does not prove causation.

## Evaluation metrics

### Accuracy

The percentage of all predictions that were correct.

### Precision

Of the customers predicted to churn, the percentage who actually churned.

### Recall

Of the customers who actually churned, the percentage identified by the model.

### F1-score

A balance between precision and recall.

### ROC-AUC

Measures how well the model separates churned and retained customers across different probability thresholds.

### Confusion matrix

The confusion matrix shows:

- True positives
- True negatives
- False positives
- False negatives

False negatives are especially important because they represent customers who may leave but were not identified by the model.

## Limitations

- The project uses a public sample dataset.
- It does not use time-based customer history.
- It does not truly predict churn 90 days in advance.
- It does not provide retention recommendations.
- It is not intended for private customer data without additional security controls.
- SHAP explains model behaviour but does not prove causation.

## Deployment

Commit the following files to GitHub:

    app.py
    train_model.py
    requirements.txt
    README.md
    model.pkl
    metrics.csv
    evaluation.csv
    data/telco_churn.csv

Then create a Streamlit Community Cloud application using `app.py` as the entrypoint.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SHAP
- Streamlit
- Joblib

## Project status

The ChurnIQ MVP is complete and ready for deployment after the trained model and generated evaluation files are committed to the GitHub repository.