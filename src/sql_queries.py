# ============================================================
# FILE: src/sql_queries.py
# PURPOSE: SQL-based data exploration and clean data extraction
# PHASE: 1 - Data & SQL Setup
# ============================================================

import pandas as pd
from sqlalchemy import create_engine, text

# ⚠️ REPLACE with your actual PostgreSQL password
DB_USER = "postgres"
DB_PASSWORD = "YOUR_PASSWORD"   # <-- change this
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "churn_db"

engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)


# ============================================================
# QUERY 1: Basic exploration — how many customers churned?
# WHY: First thing any analyst does — understand the target
# INTERVIEW: "I first checked class distribution to identify
#             class imbalance — a critical issue in ML."
# ============================================================
QUERY_CHURN_DISTRIBUTION = """
SELECT 
    "Churn",
    COUNT(*) AS customer_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS percentage
FROM customers
GROUP BY "Churn"
ORDER BY "Churn";
"""


# ============================================================
# QUERY 2: Average charges and tenure by churn status
# WHY: Do churners pay more/less? How long do they stay?
# INTERVIEW: "I used aggregation queries to find that churners
#             had higher monthly charges but lower tenure."
# ============================================================
QUERY_CHARGES_BY_CHURN = """
SELECT 
    "Churn",
    ROUND(AVG("MonthlyCharges")::numeric, 2) AS avg_monthly_charges,
    ROUND(AVG("tenure")::numeric, 2)          AS avg_tenure_months,
    ROUND(MIN("MonthlyCharges")::numeric, 2)  AS min_charges,
    ROUND(MAX("MonthlyCharges")::numeric, 2)  AS max_charges
FROM customers
GROUP BY "Churn";
"""


# ============================================================
# QUERY 3: Churn rate by contract type
# WHY: Contract type is likely a strong predictor
# INTERVIEW: "Month-to-month customers churned at 43% vs 3%
#             for two-year contracts — became top ML feature."
# ============================================================
QUERY_CHURN_BY_CONTRACT = """
SELECT 
    "Contract",
    COUNT(*) AS total,
    SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(
        SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 
        2
    ) AS churn_rate_pct
FROM customers
GROUP BY "Contract"
ORDER BY churn_rate_pct DESC;
"""


# ============================================================
# QUERY 4: Senior citizen churn analysis
# WHY: Demographics impact churn — also important for fairness
# ============================================================
QUERY_SENIOR_CITIZENS = """
SELECT 
    CASE WHEN "SeniorCitizen" = 1 THEN 'Senior' ELSE 'Non-Senior' END AS customer_type,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(
        SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 
        2
    ) AS churn_rate_pct
FROM customers
GROUP BY "SeniorCitizen";
"""


# ============================================================
# QUERY 5: Churn by payment method
# WHY: Payment method might signal customer commitment level
# ============================================================
QUERY_PAYMENT_METHOD = """
SELECT 
    "PaymentMethod",
    COUNT(*) AS total,
    SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(
        SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 
        2
    ) AS churn_rate_pct
FROM customers
GROUP BY "PaymentMethod"
ORDER BY churn_rate_pct DESC;
"""


# ============================================================
# QUERY 6: High-risk customers (for business action)
# WHY: Real business use — find customers to target NOW
# INTERVIEW: "I wrote a query to extract high-risk customers
#             so retention teams can take immediate action."
# ============================================================
QUERY_HIGH_RISK = """
SELECT 
    "customerID",
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "TechSupport"
FROM customers
WHERE 
    "Contract" = 'Month-to-month'
    AND "tenure" < 12
    AND "MonthlyCharges" > 65
    AND "TechSupport" = 'No'
    AND "Churn" = 'No'   -- customers who haven't churned YET
ORDER BY "MonthlyCharges" DESC
LIMIT 20;
"""


# ============================================================
# QUERY 7: Extract clean ML-ready dataset
# WHY: We remove bad rows and select relevant features for ML
# ============================================================
QUERY_ML_DATASET = """
SELECT 
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn"
FROM customers
WHERE "TotalCharges" != ' ';
"""


def run_all_queries():
    """Run all exploration queries and print results"""
    
    queries = [
        ("1. Churn Distribution",       QUERY_CHURN_DISTRIBUTION),
        ("2. Charges & Tenure by Churn", QUERY_CHARGES_BY_CHURN),
        ("3. Churn by Contract Type",    QUERY_CHURN_BY_CONTRACT),
        ("4. Senior Citizen Analysis",   QUERY_SENIOR_CITIZENS),
        ("5. Churn by Payment Method",   QUERY_PAYMENT_METHOD),
        ("6. High-Risk Customers",       QUERY_HIGH_RISK),
    ]

    for title, query in queries:
        print(f"\n{'=' * 55}")
        print(f"  QUERY: {title}")
        print(f"{'=' * 55}")
        result = pd.read_sql(text(query), engine)
        print(result.to_string(index=False))

    # Save ML-ready dataset
    print(f"\n{'=' * 55}")
    print("  Extracting ML-Ready Dataset...")
    print(f"{'=' * 55}")
    ml_data = pd.read_sql(text(QUERY_ML_DATASET), engine)
    ml_data.to_csv("data/churn_clean.csv", index=False)
    print(f"✅ Clean dataset saved → data/churn_clean.csv")
    print(f"   Shape: {ml_data.shape[0]} rows × {ml_data.shape[1]} columns")


if __name__ == "__main__":
    run_all_queries()
