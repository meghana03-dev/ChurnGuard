# ChurnGuard – Customer Churn Prediction & Intelligence Dashboard

ChurnGuard is a machine learning-powered dashboard designed to predict customer churn, analyse customer behaviour, and provide actionable insights to support customer retention.

## Project Overview

Customer churn occurs when customers stop using a company's products or services. Identifying customers who are likely to leave helps businesses take proactive steps to improve customer retention.

ChurnGuard analyses customer information and estimates the likelihood of churn through an interactive dashboard.

## Key Features

- **Churn Prediction:** Predict whether a customer is likely to leave or stay.
- **Risk Assessment:** Categorise customers into Low, Medium, and High churn risk.
- **Customer Segmentation:** Identify different customer groups based on their behaviour.
- **Customer Insights:** Analyse tenure, billing, contracts, and service usage.
- **Retention Recommendations:** Provide suggestions to help reduce customer churn.
- **Interactive Dashboard:** Explore predictions and customer statistics through a user-friendly interface.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Plotly
- Joblib

## Dataset

The project uses the IBM Telco Customer Churn dataset, containing customer information, service details, billing information, and churn status.

## Project Structure

```text
ChurnGuard/
├── app.py
├── requirements.txt
├── customer_segments.json
├── model/
│   └── churnguard_artifacts.joblib
├── telco_data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── README.md
└── .gitignore
```

## Run Locally

1. Clone the repository:

```bash
git clone https://github.com/meghana03-dev/ChurnGuard.git
```

2. Open the project directory:

```bash
cd ChurnGuard
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Project Goal

The goal of ChurnGuard is to turn customer data into meaningful insights, helping businesses identify potential churn and make better customer-retention decisions.

---

**Developed as a Machine Learning Project.**
