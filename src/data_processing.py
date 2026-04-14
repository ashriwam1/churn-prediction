# ============================================================
# FILE: src/data_processing.py
# PURPOSE: Clean and preprocess data for ML models
# PHASE: 2 - Data Processing & Feature Engineering
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import os

# -------------------------------------------------------
# WHAT: This script handles all data cleaning steps
# WHY:  Raw data is always messy — ML models need clean,
#       numerical, scaled data to work properly
# -------------------------------------------------------


def load_data(filepath="data/churn_clean.csv"):
    """Load the clean dataset extracted from SQL"""
    df = pd.read_csv(filepath)
    print(f"✅ Loaded data: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def fix_total_charges(df):
    """
    WHAT: TotalCharges column has spaces instead of NaN
    WHY:  Models can't handle string values — must be float
    HOW:  Convert to numeric, coerce errors → NaN → drop
    INTERVIEW: 'I found that TotalCharges had 11 blank string
                values which pandas read as object dtype. 
                I coerced them to NaN and dropped those rows 
                since 11/7043 is negligible (<0.2%).'
    """
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["TotalCharges"])
    after = len(df)
    print(f"✅ Fixed TotalCharges: dropped {before - after} rows with blank values")
    return df


def encode_target(df):
    """
    WHAT: Convert target column 'Churn' from Yes/No to 1/0
    WHY:  ML models need numerical labels, not strings
    """
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    print(f"✅ Target encoded: Churn distribution:")
    print(df["Churn"].value_counts())
    return df


def encode_binary_columns(df):
    """
    WHAT: Encode columns with only 2 unique values (Yes/No, Male/Female)
    WHY:  Simple binary mapping is cleaner than one-hot for binary cols
    INTERVIEW: 'I separated binary and multi-category columns and
                applied different encoding strategies to each.'
    """
    binary_cols = [
        "gender", "Partner", "Dependents", "PhoneService",
        "PaperlessBilling"
    ]

    binary_maps = {
        "gender": {"Male": 1, "Female": 0},
        "Partner": {"Yes": 1, "No": 0},
        "Dependents": {"Yes": 1, "No": 0},
        "PhoneService": {"Yes": 1, "No": 0},
        "PaperlessBilling": {"Yes": 1, "No": 0},
    }

    for col, mapping in binary_maps.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    print(f"✅ Binary columns encoded: {list(binary_maps.keys())}")
    return df


def encode_categorical_columns(df):
    """
    WHAT: One-Hot Encode multi-category columns
    WHY:  Models can't understand 'Month-to-month' as a string.
          One-hot creates separate binary columns for each category.
    INTERVIEW: 'I used one-hot encoding for multi-class categorical
                features to avoid ordinal assumptions. drop_first=True
                avoids multicollinearity (dummy variable trap).'
    """
    multi_cat_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"
    ]

    df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)
    print(f"✅ Categorical columns one-hot encoded")
    print(f"   New shape after encoding: {df.shape}")
    return df


def engineer_features(df):
    """
    WHAT: Create new features from existing ones
    WHY:  Feature engineering often improves model performance
          significantly — shows business thinking + ML skill
    INTERVIEW: 'I created derived features like charge-per-month
                ratio and tenure buckets to capture non-linear
                relationships that raw features might miss.'
    """
    # Avg monthly charge over lifetime
    df["charges_per_month_ratio"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # Tenure buckets: new / mid / loyal customer
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=[0, 1, 2, 3]   # 0=new, 1=mid, 2=established, 3=loyal
    ).astype(int)

    # High value customer flag
    df["is_high_value"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

    print("✅ Feature engineering complete:")
    print("   + charges_per_month_ratio")
    print("   + tenure_group")
    print("   + is_high_value")
    return df


def scale_features(X_train, X_test):
    """
    WHAT: StandardScaler normalizes features to mean=0, std=1
    WHY:  Models like Logistic Regression, KNN, and Neural Networks
          are sensitive to feature scale. A feature with range 0-100
          will dominate one with range 0-1 without scaling.
    INTERVIEW: 'I fit the scaler ONLY on training data and then
                transform both train and test. This prevents data
                leakage — test data statistics must not influence
                the model at all.'
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform train
    X_test_scaled = scaler.transform(X_test)          # only transform test
    print("✅ Features scaled using StandardScaler")
    print("   ⚠️  Scaler fit ONLY on training data (no data leakage)")
    return X_train_scaled, X_test_scaled, scaler


def split_data(df, test_size=0.2, random_state=42):
    """
    WHAT: Split data into train (80%) and test (20%) sets
    WHY:  We train on 80% and evaluate on unseen 20% to measure
          how well the model generalizes to new data
    INTERVIEW: 'I used a 80/20 train-test split with random_state=42
                for reproducibility. Stratify=y ensures both splits
                maintain the same churn ratio — critical for imbalanced data.'
    """
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y              # maintain churn ratio in both splits
    )

    print(f"\n✅ Data split complete:")
    print(f"   Train: {X_train.shape[0]} rows ({100-test_size*100:.0f}%)")
    print(f"   Test : {X_test.shape[0]} rows ({test_size*100:.0f}%)")
    print(f"   Train churn rate: {y_train.mean():.2%}")
    print(f"   Test churn rate : {y_test.mean():.2%}")

    return X_train, X_test, y_train, y_test


def run_full_pipeline():
    """Run complete preprocessing pipeline"""
    print("\n" + "=" * 55)
    print("  RUNNING DATA PREPROCESSING PIPELINE")
    print("=" * 55)

    df = load_data()
    df = fix_total_charges(df)
    df = encode_target(df)
    df = encode_binary_columns(df)
    df = encode_categorical_columns(df)
    df = engineer_features(df)

    X_train, X_test, y_train, y_test = split_data(df)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Save processed data
    os.makedirs("data", exist_ok=True)
    pd.DataFrame(X_train_scaled, columns=X_train.columns).to_csv("data/X_train.csv", index=False)
    pd.DataFrame(X_test_scaled, columns=X_test.columns).to_csv("data/X_test.csv", index=False)
    y_train.to_csv("data/y_train.csv", index=False)
    y_test.to_csv("data/y_test.csv", index=False)

    print("\n✅ All processed files saved to data/ folder")
    print("   → data/X_train.csv")
    print("   → data/X_test.csv")
    print("   → data/y_train.csv")
    print("   → data/y_test.csv")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


if __name__ == "__main__":
    run_full_pipeline()
