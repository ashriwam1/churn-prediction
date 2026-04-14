# ============================================================
# FILE: src/db_setup.py
# PURPOSE: Load raw CSV data into PostgreSQL database
# PHASE: 1 - Data & SQL Setup
# ============================================================

import pandas as pd
from sqlalchemy import create_engine, text
import os

# -------------------------------------------------------
# WHAT: SQLAlchemy is a Python library that lets us talk
#       to databases using Python code instead of raw SQL
# WHY:  It's safer (prevents SQL injection) and more
#       Pythonic than writing raw connection strings
# -------------------------------------------------------

# ⚠️ REPLACE with your actual PostgreSQL password
DB_USER = "postgres"
DB_PASSWORD = "YOUR_PASSWORD"   # <-- change this
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "churn_db"

def get_engine():
    """Create and return SQLAlchemy engine"""
    connection_string = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(connection_string)
    return engine


def load_data_to_db():
    """Load CSV data into PostgreSQL"""

    # Step 1: Load CSV into Pandas
    csv_path = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    if not os.path.exists(csv_path):
        print("❌ ERROR: Dataset not found!")
        print("👉 Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print(f"👉 Place it in: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    print("=" * 50)
    print("📊 DATASET OVERVIEW")
    print("=" * 50)
    print(f"Shape        : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Columns      : {df.columns.tolist()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nFirst 3 rows:\n{df.head(3)}")

    # Step 2: Connect to PostgreSQL
    engine = get_engine()

    # Step 3: Push dataframe to PostgreSQL
    # 'replace' → drops & recreates table each time (safe for dev)
    df.to_sql(
        name="customers",       # table name in PostgreSQL
        con=engine,
        if_exists="replace",    # replace if already exists
        index=False             # don't write pandas index as a column
    )

    print("\n✅ Data successfully loaded into PostgreSQL!")
    print(f"   Table: 'customers'")
    print(f"   Rows : {len(df)}")


if __name__ == "__main__":
    load_data_to_db()
