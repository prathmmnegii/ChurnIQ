# ChurnIQ

### Explainable Telecom Customer Churn Prediction

ChurnIQ is a minimal, browser-based machine-learning application that predicts whether a telecom customer is likely to leave and explains the factors influencing that prediction.

The project demonstrates the complete AI/ML workflow:

~~~text
Customer data
      ↓
Data cleaning
      ↓
Feature preprocessing
      ↓
Logistic Regression model
      ↓
Churn probability
      ↓
SHAP explanation
~~~

---

## Project objective

Telecommunication companies collect information about customer contracts, services, tenure, payment methods, and charges. This information can be used to identify patterns associated with customer churn.

ChurnIQ uses historical customer data to:

- Predict the probability that a customer will churn.
- Classify the customer as low, medium, or high risk.
- Explain which features influenced the prediction.
- Demonstrate important machine-learning concepts through a simple interface.

This project is intended for educational purposes and is not a complete production customer-retention system.

---

## Main features

### Customer churn prediction

The application accepts customer information through a Streamlit form and returns:

- Churn probability
- Risk category
- A short interpretation of the result

### Global feature importance

The application displays the features that have the greatest overall influence on the Logistic Regression model.

This helps answer:

> Which customer attributes does the model rely on most?

### Individual SHAP explanation

SHAP explains the prediction for one customer.

- A positive contribution increases predicted churn risk.
- A negative contribution reduces predicted churn risk.

This helps answer:

> Why did the model give this particular customer a specific risk score?

### Model evaluation

The application displays:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- ROC curve
- Precision–recall curve

The actual values are generated during training and saved in `metrics.csv`.

---

## Machine-learning concepts demonstrated

### Supervised learning

The model learns from historical customer records where the actual churn outcome is already known.

### Binary classification

The target has two possible outcomes:

~~~text
1 = Churned
0 = Retained
~~~

### Numerical preprocessing

Numerical columns are:

- Filled when values are missing using median imputation.
- Standardised using `StandardScaler`.

Numerical features include:

- Senior citizen status
- Tenure
- Monthly charges
- Total charges

### Categorical preprocessing

Categorical columns are:

- Filled when values are missing using the most common value.
- Converted into numerical values using one-hot encoding.

Categorical features include:

- Contract
- Internet service
- Payment method
- Technical support
- Online security
- Paperless billing

### Logistic Regression

ChurnIQ uses Logistic Regression because it is:

- Suitable for binary classification.
- Fast to train.
- Easy to understand.
- Able to produce probability estimates.
- Compatible with coefficient-based feature interpretation.

The model uses balanced class weights because churned customers may be fewer than retained customers.

### SHAP explainability

SHAP assigns a contribution value to each transformed feature.

For an individual prediction:

~~~text
Positive SHAP value → increases churn risk
Negative SHAP value → decreases churn risk
~~~

SHAP explanations describe model behaviour. They should not automatically be interpreted as proof that one feature directly causes customer churn.

---

## Dataset

The project expects the standard IBM Telco Customer Churn CSV dataset.

Place the file at:

~~~text
data/telco_churn.csv
~~~

The dataset should contain fields similar to:

~~~text
customerID
SeniorCitizen
tenure
MonthlyCharges
TotalCharges
Contract
InternetService
PaymentMethod
TechSupport
OnlineSecurity
PaperlessBilling
Churn
~~~

The training script also handles common variations such as:

- `Total Charges`
- `Tenure Months`
- `Churn Label`
- `Customer ID`

The dataset is used as a public sample for learning. Do not upload private or personally identifiable customer data to a public repository.

---

## Project structure

~~~text
ChurnIQ/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── telco_churn.csv
│
├── model.pkl
├── metrics.csv
└── evaluation.csv
~~~

### File explanations

| File | Purpose |
|---|---|
| `app.py` | Streamlit browser interface |
| `train_model.py` | Cleans the data, trains the model, and saves results |
| `telco_churn.csv` | Input dataset |
| `model.pkl` | Trained preprocessing pipeline and Logistic Regression model |
| `metrics.csv` | Model performance metrics |
| `evaluation.csv` | Test-set predictions and probabilities |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |

---

## Installation

Open the project folder:

~~~bash
cd ChurnIQ
~~~

Optional: create a virtual environment:

~~~bash
python -m venv .venv
~~~

Activate it on Windows:

~~~powershell
.venv\Scripts\activate
~~~

Install the dependencies:

~~~bash
pip install -r requirements.txt
~~~

---

## Train the model

Make sure the dataset exists at:

~~~text
data/telco_churn.csv
~~~

Then run:

~~~bash
python train_model.py
~~~

The script creates:

~~~text
model.pkl
metrics.csv
evaluation.csv
~~~

The model uses an 80/20 stratified train-test split with a fixed random seed for reproducibility.

---

## Run the application

After training, start the Streamlit application:

~~~bash
streamlit run app.py
~~~

The application will open in a browser, usually at:

~~~text
http://localhost:8501
~~~

The application has three tabs.

### Overview

Displays:

- Total customer count
- Overall churn rate
- Churn distribution

### Predict churn

Allows the user to enter customer details and receive a churn prediction.

### Explain the model

Displays:

- Global feature importance
- Model metrics
- Confusion matrix
- ROC curve
- Precision–recall curve

---

## Risk categories

The application uses the following initial probability thresholds:

| Probability | Category |
|---:|---|
| Below 30% | Low risk |
| 30% to below 60% | Medium risk |
| 60% or higher | High risk |

These thresholds are demonstration values. A real business would select thresholds using retention costs, customer value, and operational capacity.

---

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

### PR-AUC

Measures precision–recall performance and is useful when the churn class is smaller than the retained class.

### Confusion matrix

The confusion matrix shows:

- True positives
- True negatives
- False positives
- False negatives

False negatives are especially important in churn prediction because they represent customers who may leave but were not identified by the model.

---

## Deployment with Streamlit Community Cloud

Before deployment, commit these files to GitHub:

~~~text
app.py
train_model.py
requirements.txt
README.md
model.pkl
metrics.csv
evaluation.csv
data/telco_churn.csv
~~~

The trained model and evaluation files must be available to the deployed application.

Then:

1. Push the project to GitHub.
2. Open Streamlit Community Cloud.
3. Select **Create app**.
4. Choose the GitHub repository and branch.
5. Set the main file to `app.py`.
6. Click **Deploy**.

The application can then be accessed through its Streamlit URL.

---

## Limitations

This project has several limitations:

- It uses a relatively small public sample dataset.
- It does not use time-based customer history.
- It does not truly predict churn 90 days in advance.
- The risk thresholds are demonstration values.
- The model does not provide retention recommendations.
- The model does not use real-time customer information.
- No authentication or private data protection has been implemented.
- SHAP explanations describe model behaviour and do not prove causation.

For a real 90-day early-warning system, the dataset would need dated customer snapshots and a clearly defined future churn period.

---

## Possible future improvements

- Add time-based validation.
- Use customer activity history.
- Add calibrated probabilities.
- Add retention recommendation rules.
- Add batch CSV prediction.
- Add model versioning.
- Add authentication.
- Add monitoring for data drift.
- Compare Logistic Regression with tree-based models.

These features are intentionally outside the minimal educational version.

---

## Learning outcomes

After completing ChurnIQ, you should be able to explain:

- What supervised learning is.
- Why churn prediction is binary classification.
- Why categorical variables need encoding.
- Why numerical variables may need scaling.
- Why a train-test split is required.
- How Logistic Regression produces probabilities.
- What accuracy, precision, recall, and F1-score mean.
- How confusion matrices evaluate classification errors.
- What ROC-AUC and PR-AUC measure.
- How SHAP explains individual model predictions.
- How a trained model can be connected to a user interface.

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SHAP
- Streamlit
- Joblib

---

## Project status

The ChurnIQ local MVP is complete and ready for deployment after the trained model and generated evaluation files are committed to the GitHub repository.