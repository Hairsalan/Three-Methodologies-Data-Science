"""Reusable data and model functions for the CRISP-DM Telco churn project.

This file is the single source of truth: the notebook embeds an exact copy of
it (inserted by ``notebooks/build_notebook.py``), and the Streamlit app, batch
scorer and tests import it directly.
"""
from pathlib import Path
import os
import shutil
import subprocess
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = "Telco-Customer-Churn.csv"
KAGGLE_DATASET = "blastchar/telco-customer-churn"
KAGGLE_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PUBLIC_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
              "master/data/Telco-Customer-Churn.csv")

TARGET = "Churn"
ID_COL = "customerID"
SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "num_services",
                    "avg_monthly_spend"]
CATEGORICAL_FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents",
                        "PhoneService", "MultipleLines", "InternetService",
                        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                        "PaperlessBilling", "PaymentMethod"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# the 19 raw attributes a scoring input must contain (customerID and Churn optional)
RAW_INPUT_COLUMNS = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
                     "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                     "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                     "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
                     "MonthlyCharges", "TotalCharges"]


def missing_input_columns(df):
    """Raw columns required for scoring that are absent from ``df`` (empty list = OK)."""
    return [c for c in RAW_INPUT_COLUMNS if c not in df.columns]


# Levels observed in the training data; anything else is rejected at scoring time.
ALLOWED_LEVELS = {
    "gender": {"Female", "Male"}, "SeniorCitizen": {0, 1, "0", "1", "No", "Yes"},
    "Partner": {"Yes", "No"}, "Dependents": {"Yes", "No"}, "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    **{c: {"Yes", "No", "No internet service"} for c in
       ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"]},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {"Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"},
}
NUMERIC_RANGES = {"tenure": (0, 100), "MonthlyCharges": (0, 1000)}


def validate_input(df):
    """Return a list of human-readable problems with a raw scoring input (empty = valid).

    Checks: required columns, non-empty, numeric types and plausible ranges for
    tenure/MonthlyCharges, TotalCharges numeric or blank and non-negative, no
    missing or unseen categorical levels.
    """
    problems = []
    missing = missing_input_columns(df)
    if missing:
        return [f"The file is missing required columns: {missing}"]
    if df.empty:
        return ["The file contains no rows."]
    for col, (lo, hi) in NUMERIC_RANGES.items():
        num = pd.to_numeric(df[col], errors="coerce")
        bad = num.isna() | (num < lo) | (num > hi)
        if bad.any():
            problems.append(f"{col}: {int(bad.sum())} row(s) not a number in [{lo}, {hi}]")
    tc = df["TotalCharges"].astype(str).str.strip()
    tc_num = pd.to_numeric(tc, errors="coerce")
    bad_tc = (tc_num.isna() & (tc != "") & (tc.str.lower() != "nan")) | (tc_num < 0)
    if bad_tc.any():
        problems.append(f"TotalCharges: {int(bad_tc.sum())} row(s) not a non-negative number or blank")
    for col, allowed in ALLOWED_LEVELS.items():
        bad = ~df[col].isin(allowed)
        if bad.any():
            examples = sorted(map(str, df.loc[bad, col].unique()))[:3]
            problems.append(f"{col}: {int(bad.sum())} row(s) with missing/unknown values, e.g. {examples}")
    return problems


def get_data(data_dir="data"):
    """Return the path of the raw CSV, obtaining it if needed.

    Order: (1) file already present (e.g. manual upload), (2) Kaggle API if a
    token is configured, (3) public IBM GitHub copy of the same dataset.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / DATA_FILE
    if target.exists():
        return target
    has_token = ((Path.home() / ".kaggle" / "kaggle.json").exists()
                 or bool(os.environ.get("KAGGLE_USERNAME")))
    if shutil.which("kaggle") and has_token:
        try:
            subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
                            "-p", str(data_dir), "--unzip"], check=True)
            shutil.move(str(data_dir / KAGGLE_FILE), str(target))
            return target
        except Exception as exc:  # fall back to the public URL
            print("Kaggle download failed, using public URL:", exc)
    urllib.request.urlretrieve(PUBLIC_URL, target)
    return target


def load_raw(path):
    return pd.read_csv(path)


def clean(df):
    """Fix types and encode the target. Does not drop any customers.

    * ``TotalCharges`` is stored as text; 11 blank values belong to customers
      with ``tenure == 0`` who have not been billed yet, so they are set to 0.
      A blank for a customer with tenure > 0 (never observed in the data, but
      possible in new scoring inputs) is set to tenure * MonthlyCharges, which
      the data shows is an accurate approximation (median ratio 1.000).
    * ``SeniorCitizen`` is a 0/1 code and is converted to "No"/"Yes" so that it
      is treated like the other binary categorical attributes.
    * ``Churn`` is mapped to 1 (Yes) / 0 (No).
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(),
                                       errors="coerce")        # blank -> NaN
    blank = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[blank, "TotalCharges"] = 0.0
    other = df["TotalCharges"].isna()
    df.loc[other, "TotalCharges"] = df.loc[other, "tenure"] * df.loc[other, "MonthlyCharges"]
    if df["SeniorCitizen"].dtype != object:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    if TARGET in df.columns and df[TARGET].dtype == object:
        df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return df


def add_features(df):
    """Row-wise engineered features (no information from other rows, so no leakage).

    * ``num_services``: count of subscribed add-on/phone services plus internet.
    * ``avg_monthly_spend``: TotalCharges / tenure (MonthlyCharges when tenure is 0).
    """
    df = df.copy()
    services = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["num_services"] = services + (df["InternetService"] != "No").astype(int)
    df["avg_monthly_spend"] = np.where(df["tenure"] > 0,
                                       df["TotalCharges"] / df["tenure"].clip(lower=1),
                                       df["MonthlyCharges"])
    return df


def prepare(df):
    """Full row-level preparation used identically in training and scoring."""
    return add_features(clean(df))


def build_preprocessor():
    """Scaling + one-hot encoding; fitted only inside a Pipeline on training folds."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def classification_metrics(y_true, proba, threshold=0.5):
    """All evaluation metrics used in the project for one probability vector."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def expected_profit(y_true, proba, threshold, value_saved=500.0, contact_cost=50.0,
                    success_rate=0.3):
    """Campaign profit under explicit, assumed economics (see Business Understanding).

    Each targeted customer costs ``contact_cost``; a targeted true churner is
    retained with probability ``success_rate``, which is worth ``value_saved``.
    """
    y_true = np.asarray(y_true)
    targeted = np.asarray(proba) >= threshold
    tp = np.sum(targeted & (y_true == 1))
    return float(tp * success_rate * value_saved - targeted.sum() * contact_cost)


def risk_band(p, threshold, high_cutoff):
    """Low: below the operating threshold (not contacted). Medium: contacted.
    High: contacted and score >= ``high_cutoff``. In deployment ``high_cutoff`` is
    the 90th percentile of out-of-fold training scores (stored in the model
    metadata), i.e. the top risk decile, which receives the most generous offers."""
    if p >= max(high_cutoff, threshold):
        return "High"
    if p >= threshold:
        return "Medium"
    return "Low"


def recommended_actions(row):
    """Heuristic, rule-based retention actions.

    The rules encode segment-level associations found in Data Understanding /
    Evaluation (e.g. month-to-month contracts churn more). They are NOT derived
    from this customer's individual model contributions and are not causal; they
    are suggestions for a retention agent to consider.
    """
    actions = []
    if row.get("Contract") == "Month-to-month":
        actions.append("Offer a discounted 12-month contract upgrade")
    if row.get("tenure", 99) <= 12:
        actions.append("Enrol in early-tenure onboarding / check-in programme")
    if row.get("InternetService") != "No" and row.get("TechSupport") == "No":
        actions.append("Offer a free TechSupport trial")
    if row.get("InternetService") != "No" and row.get("OnlineSecurity") == "No":
        actions.append("Offer a free OnlineSecurity trial")
    if row.get("PaymentMethod") == "Electronic check":
        actions.append("Incentivise switching to automatic payment")
    return actions or ["No specific action; standard service"]


def cramers_v(x, y):
    """Cramer's V (bias-uncorrected) and chi-square p-value for two categorical series."""
    from scipy.stats import chi2_contingency
    table = pd.crosstab(x, y)
    chi2, p, _, _ = chi2_contingency(table, correction=False)
    n = table.values.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))), float(p)


def psi(expected, actual, bins=10, eps=1e-4):
    """Population Stability Index between a reference and a new sample.

    Numeric input: reference-quantile bins. Categorical input: one bin per level
    (levels unseen in the reference get their own bin). PSI = sum (a-e) ln(a/e).
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
    """
    expected, actual = pd.Series(expected), pd.Series(actual)
    if pd.api.types.is_numeric_dtype(expected):
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
        a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    else:
        levels = sorted(set(expected.astype(str)) | set(actual.astype(str)))
        e = expected.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
        a = actual.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def expected_calibration_error(y_true, proba, n_bins=10):
    """ECE with equal-width score bins (Guo et al., 2017): sum_b (n_b/n) * |mean(y_b) - mean(p_b)|.

    Binning by score *value* keeps tied scores together (equal-frequency binning of sorted rows splits
    ties arbitrarily and reports spurious error, e.g. for a constant predictor).
    """
    y_true, proba = np.asarray(y_true, dtype=float), np.asarray(proba, dtype=float)
    bins = np.minimum((proba * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(y_true[bins == b].mean() - proba[bins == b].mean())
                     for b in np.unique(bins)))


def max_share_shift(expected, actual):
    """Largest absolute change (in proportion points) of any category's share.

    Complements PSI for categorical monitoring: PSI can stay below its alarm level
    even when the share of one important level moves by 20+ points.
    """
    expected, actual = pd.Series(expected).astype(str), pd.Series(actual).astype(str)
    levels = sorted(set(expected) | set(actual))
    e = expected.value_counts(normalize=True).reindex(levels, fill_value=0)
    a = actual.value_counts(normalize=True).reindex(levels, fill_value=0)
    return float((a - e).abs().max())
