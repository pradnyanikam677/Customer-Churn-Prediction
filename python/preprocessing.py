"""
Day 42 - Encoding and Scaling: reusable preprocessing for the Customer Churn Prediction project.

What this module provides
  * split_features_target()  - separates X and y, removes identifiers and leakage-risk columns, encodes the target as 1/0
  * get_feature_types()      - finds numerical and categorical feature names
  * build_preprocessor()     - ColumnTransformer that imputes, scales and one-hot encodes
  * the same steps can be placed in front of any model:  Pipeline([("preprocessor", ...), ("classifier", model)])

All transformations are FITTED ON TRAINING DATA ONLY (call .fit() on the training set, then .transform() on new data).

Usage (from the folder that contains feature_engineered_data.csv):
    python preprocessing.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COL = "CustomerID"
# Satisfaction score and days since last contact may be recorded after a customer decides to leave (possible data leakage)
LEAKAGE_RISK_COLS = ["SatisfactionScore", "DaysSinceLastContact"]
DROP_COLS = [ID_COL] + LEAKAGE_RISK_COLS
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_data(path):
    """Read the feature-engineered dataset (Day 41)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def split_features_target(df, drop_cols=DROP_COLS):
    """Task 1: separate X and y.

    * identifiers and leakage-risk columns are removed from X
    * the target is converted to 1 (churned) / 0 (stayed)
    """
    X = df.drop(columns=[TARGET] + [c for c in drop_cols if c in df.columns])
    y = (df[TARGET] == "Yes").astype(int)
    return X, y


def get_feature_types(X):
    """Task 2: numerical and categorical feature names.

    Numerical = any numeric dtype. Categorical = everything else (object, string, category, bool).
    (This is the task's dtype selection written so that it also works with the string dtype of newer pandas versions.)
    """
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    return numeric_features, categorical_features


def make_one_hot_encoder():
    """One-hot encoder that ignores categories it has not seen in training; Yes/No columns become one 0/1 column."""
    try:
        return OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    except TypeError:                                   # older scikit-learn versions
        return OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse=False)


def build_preprocessor(numeric_features, categorical_features):
    """Task 5: ColumnTransformer with two Pipelines.

    numerical  : impute missing values with the MEDIAN -> StandardScaler
    categorical: impute missing values with the MOST FREQUENT category -> one-hot encoding
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])


def main():
    p = argparse.ArgumentParser(description="Demonstrate the preprocessing pipeline")
    p.add_argument("--input", default="feature_engineered_data.csv")
    a = p.parse_args()

    df = load_data(a.input)
    X, y = split_features_target(df)
    numeric_features, categorical_features = get_feature_types(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_t = preprocessor.fit_transform(X_train)     # fit on TRAINING data only
    X_test_t = preprocessor.transform(X_test)           # test data only transformed with training statistics

    print("Features before:", X.shape[1], "(numerical:", len(numeric_features), "| categorical:", len(categorical_features), ")")
    print("Training matrix :", X_train_t.shape, "| test matrix:", X_test_t.shape)
    print("Missing values after preprocessing:", int(np.isnan(X_train_t).sum() + np.isnan(X_test_t).sum()))


if __name__ == "__main__":
    main()
