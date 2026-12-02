"""
Day 38 - Data Cleaning for the Customer Churn Prediction project.

Reads the RAW dataset (never modified), applies documented cleaning steps and
writes the cleaned dataset. Every step is recorded in a cleaning log.

Usage (from the project root folder):
    python src/clean_data.py
    python src/clean_data.py --input data/raw/Customer_Churn_Prediction.csv --output data/processed/cleaned_customer_churn.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ID_COL = "CustomerID"
TARGET = "Churn"
NUMERIC_COLS = ["TenureMonths", "MonthlyCharges", "TotalCharges", "SupportCallsLast90Days",
                "AvgMonthlyDataUsageGB", "AvgMonthlyCalls", "SatisfactionScore", "DaysSinceLastContact"]
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies"]


def missing_table(df):
    """Task 1: missing count and percentage for every column that has missing values."""
    count = df.isnull().sum()
    pct = count / len(df) * 100
    out = pd.DataFrame({"Missing Values": count, "Missing %": pct.round(2)})
    return out[out["Missing Values"] > 0]


def iqr_table(df, cols):
    """Task 6: IQR outlier summary for numeric columns."""
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({"Column": c, "Min": s.min(), "Q1": q1, "Q3": q3, "Max": s.max(),
                     "Lower bound": lo, "Upper bound": hi, "Outliers": n_out})
    return pd.DataFrame(rows)


def clean(raw):
    """Return (cleaned_dataframe, log_dict). The input dataframe is not modified."""
    df = raw.copy()
    log = {"original_rows": len(df), "original_columns": df.shape[1], "steps": []}

    def step(task, issue, rows, action, reason):
        log["steps"].append({"task": task, "issue": issue, "rows": int(rows), "action": action, "reason": reason})

    log["missing_before"] = {c: int(v) for c, v in df.isnull().sum().items() if v > 0}
    log["dtypes_before"] = {c: ("object" if str(t) in ("str", "string") else str(t)) for c, t in df.dtypes.items()}

    # ---- Task 2: missing values ------------------------------------------------
    # Target: never impute. Drop rows with unknown label (none expected).
    n_bad_target = int(df[TARGET].isnull().sum())
    df = df[df[TARGET].notnull()].copy()
    step("Task 2", "Missing target (Churn)", n_bad_target, "Rows with missing Churn removed (none found)",
         "A true outcome is required for supervised learning; target is never imputed")

    # OnlineBackup: rule-based first, then mode within InternetService group
    m = df["OnlineBackup"].isnull() & (df["InternetService"] == "No")
    df.loc[m, "OnlineBackup"] = "No internet service"
    step("Task 2", "OnlineBackup missing, customer has no internet", m.sum(),
         "Filled with 'No internet service'",
         "All other add-on columns use this label for customers without internet, so the value is known from business rules")
    m = df["OnlineBackup"].isnull()
    group_mode = df.groupby("InternetService")["OnlineBackup"].agg(lambda s: s.mode().iloc[0])
    df.loc[m, "OnlineBackup"] = df.loc[m, "InternetService"].map(group_mode)
    step("Task 2", "OnlineBackup missing, customer has internet", m.sum(),
         "Mode imputation within each InternetService type",
         "Categorical column; mode is the standard choice and grouping by internet type keeps the imputed value realistic")

    # AvgMonthlyDataUsageGB: 0 for no internet, group median otherwise
    col = "AvgMonthlyDataUsageGB"
    m = df[col].isnull() & (df["InternetService"] == "No")
    df.loc[m, col] = 0.0
    step("Task 2", "AvgMonthlyDataUsageGB missing, customer has no internet", m.sum(), "Filled with 0",
         "Every non-missing no-internet customer has exactly 0 GB usage")
    m = df[col].isnull()
    group_median = df[df["InternetService"] != "No"].groupby("InternetService")[col].median()
    df.loc[m, col] = df.loc[m, "InternetService"].map(group_median)
    step("Task 2", "AvgMonthlyDataUsageGB missing, customer has internet", m.sum(),
         "Median imputation within each InternetService type",
         "Data usage is right-skewed (max 240 GB vs median about 42 GB), so the median is safer than the mean")

    # SatisfactionScore and DaysSinceLastContact: median
    for col, why in [("SatisfactionScore", "Ordinal 1-5 rating; the median (3) is a valid rating and is not pulled by extremes"),
                     ("DaysSinceLastContact", "Right-skewed (median about 19 days, max 180), so the median is preferred over the mean")]:
        m = df[col].isnull()
        med = df[col].median()
        df.loc[m, col] = med
        step("Task 2", f"{col} missing", m.sum(), f"Median imputation (median = {med:g})", why)

    # ---- Task 3: duplicates ----------------------------------------------------
    log["dup_full_rows"] = int(df.duplicated().sum())
    log["dup_customer_ids"] = int(df[ID_COL].duplicated().sum())
    log["dup_ignoring_id"] = int(df.drop(columns=ID_COL).duplicated().sum())
    df = df.drop_duplicates()
    step("Task 3", "Duplicate records (full rows / repeated CustomerID / identical apart from ID)",
         log["dup_full_rows"], "None found; no rows removed",
         "Dataset grain is one row per customer; CustomerID is unique and no two customers have identical records")

    # ---- Task 4: data types ----------------------------------------------------
    coerced = {}
    for c in NUMERIC_COLS + ["SeniorCitizen"]:
        before = df[c].isnull().sum()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        coerced[c] = int(df[c].isnull().sum() - before)
    log["coerce_new_missing"] = coerced
    step("Task 4", "Numeric columns stored as text", sum(coerced.values()),
         "Checked with pd.to_numeric(errors='coerce'): no new missing values", "All numeric columns were already numeric")
    df["SatisfactionScore"] = df["SatisfactionScore"].round().astype("int64")
    df["DaysSinceLastContact"] = df["DaysSinceLastContact"].round().astype("int64")
    step("Task 4", "SatisfactionScore and DaysSinceLastContact stored as float64 (caused by missing values)",
         len(df), "Converted to integer", "Whole-number measures; float type was only a side effect of missing values")

    # ---- Task 5: categorical standardisation -------------------------------------
    text_cols = [c for c in df.columns if c not in NUMERIC_COLS + ["SeniorCitizen"] and c != ID_COL]
    changed = 0
    for c in text_cols:
        cleaned = df[c].astype("string").str.strip()
        changed += int((cleaned.fillna("") != df[c].astype("string").fillna("")).sum())
        df[c] = cleaned.astype(object)
    collapse = {c: int(df[c].nunique() - df[c].str.lower().nunique()) for c in text_cols}
    log["case_variants"] = collapse
    step("Task 5", "Inconsistent spelling, case or spaces in categories", changed,
         "Stripped spaces; checked case variants: none found",
         "Categories were already consistent. 'No internet service' and 'No phone service' were NOT merged with 'No' (different business meaning)")

    # ---- Task 7 validation checks (invalid values) -------------------------------
    checks = []
    num_all = df.select_dtypes("number")
    checks.append(("Negative numeric values", "Any numeric value < 0", int((num_all < 0).sum().sum()), "None found"))
    checks.append(("SatisfactionScore outside 1-5", "Score < 1 or > 5",
                   int(((df.SatisfactionScore < 1) | (df.SatisfactionScore > 5)).sum()), "None found"))
    checks.append(("PhoneService = No but has call minutes", "AvgMonthlyCalls > 0 when no phone service",
                   int(((df.PhoneService == "No") & (df.AvgMonthlyCalls > 0)).sum()), "None found"))
    checks.append(("InternetService = No but has data usage", "AvgMonthlyDataUsageGB > 0 when no internet",
                   int(((df.InternetService == "No") & (df.AvgMonthlyDataUsageGB > 0)).sum()), "None found"))
    inc = sum(int((df[c] != "No internet service")[df.InternetService == "No"].sum()) for c in ADDON_COLS)
    checks.append(("No internet but add-on service marked Yes/No", "Add-on column is not 'No internet service' when InternetService = No", inc, "None found (after filling OnlineBackup)"))
    expected = df.TenureMonths * df.MonthlyCharges
    dev = ((df.TotalCharges - expected).abs() > 0.2 * expected) & (expected > 0)
    n_dev, n_dev_short = int(dev.sum()), int((df.loc[dev, "TenureMonths"] <= 4).sum())
    checks.append(("TotalCharges differs from Tenure x MonthlyCharges by more than 20%", "Business consistency check", n_dev,
                   f"Flagged, kept: {n_dev_short} of {n_dev} are customers with 4 months of tenure or less, where partial billing months and price changes are normal"))
    checks.append(("TenureMonths = 0", "New customers with TotalCharges = 0", int(((df.TenureMonths == 0) & (df.TotalCharges == 0)).sum()),
                   "Kept: valid new customers"))
    log["invalid_checks"] = [{"check": a, "rule": b, "rows": c, "action": d} for a, b, c, d in checks]
    log["total_charges_dev_tenure_max"] = int(df.loc[dev, "TenureMonths"].max()) if dev.any() else 0
    log["total_charges_dev_tenure_le4"] = int((df.loc[dev, "TenureMonths"] <= 4).sum())

    # ---- Task 6: outliers (investigated, none removed) -----------------------------
    log["iqr"] = iqr_table(df, NUMERIC_COLS).to_dict("records")
    step("Task 6", "Outliers: values flagged by the IQR rule across the 8 numeric columns", sum(r["Outliers"] for r in log["iqr"]),
         "Investigated; no rows removed or capped",
         "All flagged values are valid, within realistic business limits (e.g. heavy data users, many support calls, rating of 1)")

    # ---- final ----------------------------------------------------------------
    log["final_rows"] = len(df)
    log["final_columns"] = df.shape[1]
    log["missing_after"] = int(df.isnull().sum().sum())
    log["dtypes_after"] = {c: ("object" if str(t) in ("str", "string") else str(t)) for c, t in df.dtypes.items()}
    return df.reset_index(drop=True), log


def main():
    p = argparse.ArgumentParser(description="Clean the customer churn dataset")
    p.add_argument("--input", default="data/raw/Customer_Churn_Prediction.csv")
    p.add_argument("--output", default="data/processed/cleaned_customer_churn.csv")
    p.add_argument("--log", default="reports/cleaning_log.json")
    a = p.parse_args()

    raw = pd.read_csv(a.input)
    print(f"Original shape: {raw.shape}")
    print("Missing values before:\n", missing_table(raw))
    cleaned, log = clean(raw)

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(a.output, index=False)
    with open(a.log, "w") as f:
        json.dump(log, f, indent=2, default=str)

    print(f"\nCleaned shape: {cleaned.shape}")
    print("Missing values after:", log["missing_after"])
    print("Cleaned file saved to:", a.output)
    print("Cleaning log saved to:", a.log)


if __name__ == "__main__":
    main()
