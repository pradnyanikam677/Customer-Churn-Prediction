"""
Day 41 - Feature Engineering for the Customer Churn Prediction project.

Creates 10 derived features from the cleaned customer data (Day 38).
Rules followed:
  * No derived feature uses the target (Churn).
  * Only information that is available BEFORE a customer decides to leave is used.
  * All thresholds are fixed numbers (business milestones / price points), not values learned from the data,
    so exactly the same rules can be applied to new customers.

Usage (from the folder that contains the cleaned CSV):
    python feature_engineering.py
    python feature_engineering.py --input cleaned_customer_churn.csv --output feature_engineered_data.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Churn"
ID_COL = "CustomerID"
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

# Columns that are NOT used for prediction (decided in Day 36-39 and documented in Feature_Dictionary.xlsx)
LEAKAGE_RISK_COLS = ["SatisfactionScore", "DaysSinceLastContact"]

# ---- fixed thresholds --------------------------------------------------------------------------------
TENURE_BINS = [-1, 12, 36, np.inf]                   # 0-12 months | 13-36 months | 37+ months
TENURE_LABELS = ["New", "Medium", "Long-term"]
SPEND_BINS = [-np.inf, 50, 100, np.inf]              # up to 50 | 50-100 | above 100 (monthly charge)
SPEND_LABELS = ["Low", "Medium", "High"]
DATA_LOW_MAX, DATA_MEDIUM_MAX = 20, 60               # GB per month
SERVICE_POINT_BINS = [-1, 3, 5, 8]                   # services used: 0-3 | 4-5 | 6-8
CALL_POINT_BINS = [-1, 59, 119, np.inf]              # calls per month: under 60 | 60-119 | 120 or more

DERIVED_FEATURES = ["Tenure_Group", "Spending_Category", "Data_Usage_Level", "Avg_Monthly_Spend", "Spend_Change_Ratio",
                    "Services_Count", "Total_Service_Interactions", "Engagement_Score", "Auto_Payment", "New_Month_to_Month"]

# name, definition, source columns, type, reason for inclusion, leakage check
FEATURE_DICTIONARY = [
 ("Tenure_Group",
  "Customer tenure category: New (0-12 months), Medium (13-36 months), Long-term (37+ months)",
  "TenureMonths", "Categorical (ordered)",
  "Investigate churn patterns across tenure. EDA showed churn of 27.1% for new, 18.3% for medium and 11.3% for long-term customers; groups follow the 1-year and 3-year business milestones",
  "Uses tenure only (known at prediction time); fixed thresholds; no target"),
 ("Spending_Category",
  "Spending group by monthly charge: Low (50 or less), Medium (above 50 up to 100), High (above 100)",
  "MonthlyCharges", "Categorical (ordered)",
  "Explore differences in spending patterns. 50 is a natural break (every customer without internet pays 49.4 or less, every internet customer pays 51.1 or more); 100 is a round price point close to the top quartile (98.4)",
  "Uses the current bill only; fixed thresholds; no target"),
 ("Data_Usage_Level",
  "Data usage group: No internet, Low (up to 20 GB), Medium (above 20 up to 60 GB), High (above 60 GB)",
  "AvgMonthlyDataUsageGB, InternetService", "Categorical (ordered)",
  "Represent customer usage behaviour in a simple form. EDA found a weak relationship with churn, so this feature may be removed at feature-selection time",
  "Uses average usage only; fixed thresholds; no target"),
 ("Avg_Monthly_Spend",
  "Average amount actually paid per month of tenure: TotalCharges / TenureMonths (equals MonthlyCharges when tenure is 0)",
  "TotalCharges, TenureMonths, MonthlyCharges", "Numeric",
  "Represent real spending over the customer's lifetime rather than only the current bill",
  "Billing to date is known at prediction time; no target"),
 ("Spend_Change_Ratio",
  "Avg_Monthly_Spend / MonthlyCharges. Above 1 means the customer paid more on average than now (price fell); below 1 means the current bill is higher than the past average (price rose)",
  "Avg_Monthly_Spend, MonthlyCharges", "Numeric",
  "Proxy for change in spending (the dataset has no usage history, so change in usage cannot be built). Values are close to 1 for most customers, so its value is expected to be small",
  "Uses billing to date only; no target"),
 ("Services_Count",
  "Number of services the customer uses (0 to 8): phone service + internet service + 6 add-ons (security, backup, device protection, tech support, streaming TV, streaming movies)",
  "PhoneService, InternetService, 6 add-on columns", "Numeric (count)",
  "Summarise how much of the company's offering the customer uses; a wider relationship may mean stronger attachment",
  "Subscribed services are known at prediction time; no target"),
 ("Total_Service_Interactions",
  "Number of service interactions: support calls in the last 90 days + 1 if a complaint was raised",
  "SupportCallsLast90Days, ComplaintRaised", "Numeric (count)",
  "Combine the two support-contact signals into one measure of customer-service contact. EDA showed churn rising with support calls and with complaints",
  "Assumes support calls and complaints are recorded before the prediction date (to be confirmed with the data owner); no target"),
 ("Engagement_Score",
  "Engagement score from 0 to 6 = service-breadth points (0-2) + data-usage points (0-2) + call-activity points (0-2). See the Engagement Score sheet for the exact rules",
  "Services_Count, Data_Usage_Level, AvgMonthlyCalls", "Numeric (0-6)",
  "Summarise relevant engagement information in one number: how widely (services) and how actively (data, calls) the customer uses the service",
  "Uses service use only; satisfaction and contact-recency are deliberately excluded (leakage risk); no target"),
 ("Auto_Payment",
  "Yes if the payment method is automatic (credit card or bank transfer), No if the customer pays manually (electronic check or mailed check)",
  "PaymentMethod", "Binary (Yes/No)",
  "Groups the four payment methods by a business-meaningful behaviour (automatic vs. manual payment). EDA showed manual electronic-check payers churn most",
  "Uses payment method only; no target"),
 ("New_Month_to_Month",
  "1 if the customer is on a month-to-month contract AND has 12 months of tenure or less, otherwise 0",
  "ContractType, TenureMonths", "Binary (0/1)",
  "Combines the two strongest plan-related patterns from EDA (contract type and tenure) so that simple models can use their interaction",
  "Uses contract and tenure only; the pattern was noticed in EDA, but the rule is fixed by business milestones and does not use the target"),
]


def add_features(df):
    """Return a copy of df with the 10 derived features added. The target column is never read."""
    out = df.copy()

    # Task 2: tenure group
    out["Tenure_Group"] = pd.cut(out["TenureMonths"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)

    # Task 3: spending category
    out["Spending_Category"] = pd.cut(out["MonthlyCharges"], bins=SPEND_BINS, labels=SPEND_LABELS).astype(str)

    # Task 4: usage / spending / service-interaction features
    usage = out["AvgMonthlyDataUsageGB"]
    out["Data_Usage_Level"] = np.select(
        [out["InternetService"] == "No", usage <= DATA_LOW_MAX, usage <= DATA_MEDIUM_MAX],
        ["No internet", "Low", "Medium"], default="High")
    out["Avg_Monthly_Spend"] = np.where(out["TenureMonths"] > 0,
                                        out["TotalCharges"] / out["TenureMonths"].replace(0, 1),
                                        out["MonthlyCharges"]).round(2)
    out["Spend_Change_Ratio"] = (out["Avg_Monthly_Spend"] / out["MonthlyCharges"]).round(3)
    out["Services_Count"] = ((out["PhoneService"] == "Yes").astype(int)
                             + (out["InternetService"] != "No").astype(int)
                             + sum((out[c] == "Yes").astype(int) for c in ADDON_COLS))
    out["Total_Service_Interactions"] = out["SupportCallsLast90Days"] + (out["ComplaintRaised"] == "Yes").astype(int)

    # Task 5: engagement score = service breadth + data usage + call activity (each 0, 1 or 2 points)
    service_pts = pd.cut(out["Services_Count"], bins=SERVICE_POINT_BINS, labels=[0, 1, 2]).astype(int)
    data_pts = out["Data_Usage_Level"].map({"No internet": 0, "Low": 0, "Medium": 1, "High": 2}).astype(int)
    call_pts = pd.cut(out["AvgMonthlyCalls"], bins=CALL_POINT_BINS, labels=[0, 1, 2]).astype(int)
    out["Engagement_Score"] = service_pts + data_pts + call_pts

    # other business features
    out["Auto_Payment"] = np.where(out["PaymentMethod"].str.contains("automatic", case=False), "Yes", "No")
    out["New_Month_to_Month"] = ((out["ContractType"] == "Month-to-month") & (out["TenureMonths"] <= 12)).astype(int)

    # keep the target as the last column
    cols = [c for c in out.columns if c != TARGET] + ([TARGET] if TARGET in out.columns else [])
    return out[cols]


def main():
    p = argparse.ArgumentParser(description="Create derived features for the churn dataset")
    p.add_argument("--input", default="cleaned_customer_churn.csv")
    p.add_argument("--output", default="feature_engineered_data.csv")
    a = p.parse_args()
    if not Path(a.input).exists():
        raise SystemExit(f"Input file not found: {a.input}")
    df = pd.read_csv(a.input)
    result = add_features(df)
    result.to_csv(a.output, index=False)
    print(f"Input shape : {df.shape}")
    print(f"Output shape: {result.shape} (added {result.shape[1] - df.shape[1]} features)")
    print("Missing values in output:", int(result.isnull().sum().sum()))
    print("Saved:", a.output)


if __name__ == "__main__":
    main()
