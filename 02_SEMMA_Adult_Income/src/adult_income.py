"""Reusable data, transformation and assessment functions for the SEMMA Adult income project.

Single source of truth: the notebook embeds an exact copy of this file (inserted by
``notebooks/build_notebook.py``); the scoring app, batch scorer and tests import it.
"""
from pathlib import Path
import os
import shutil
import subprocess
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = "adult.csv"                        # Kaggle file name (has a header row)
KAGGLE_DATASET = "uciml/adult-census-income"
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
UCI_FILE = "adult.data"                        # identical records, no header row
RAW_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
               "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
               "hours_per_week", "native_country", "income"]
TARGET = "income_gt_50k"
SENSITIVE = ["sex", "race"]

NUMERIC_FEATURES = ["age", "education_num", "hours_per_week", "log_capital_gain",
                    "log_capital_loss"]
CATEGORICAL_FEATURES = ["workclass", "marital_group", "occupation", "relationship",
                        "native_region", "sex", "race"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FEATURES_UNAWARE = [f for f in FEATURES if f not in SENSITIVE]


def get_data(data_dir="data"):
    """Return the path of the raw data: local file -> Kaggle API -> UCI repository."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in (DATA_FILE, UCI_FILE):
        if (data_dir / name).exists():
            return data_dir / name
    has_token = ((Path.home() / ".kaggle" / "kaggle.json").exists()
                 or bool(os.environ.get("KAGGLE_USERNAME")))
    if shutil.which("kaggle") and has_token:
        try:
            subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
                            "-p", str(data_dir), "--unzip"], check=True)
            return data_dir / DATA_FILE
        except Exception as exc:
            print("Kaggle download failed, using UCI repository:", exc)
    urllib.request.urlretrieve(UCI_URL, data_dir / UCI_FILE)
    return data_dir / UCI_FILE


def load_raw(path):
    """Load either the Kaggle CSV or the UCI file into the same snake_case schema.

    '?' placeholders become NaN; surrounding whitespace is stripped.
    """
    path = Path(path)
    if path.name == UCI_FILE:
        df = pd.read_csv(path, header=None, names=RAW_COLUMNS, skipinitialspace=True)
    else:
        df = pd.read_csv(path, skipinitialspace=True)
        df.columns = [c.strip().replace(".", "_").replace("-", "_") for c in df.columns]
    for c in df.select_dtypes(object):
        df[c] = df[c].str.strip()
    df = df.replace("?", np.nan)
    df = df.dropna(how="all")
    return df[RAW_COLUMNS]


def encode_target(df):
    """income '>50K' (or '>50K.' in the UCI test file) -> 1, otherwise 0."""
    df = df.copy()
    df[TARGET] = df["income"].str.startswith(">50K").astype(int)
    return df.drop(columns="income")


MARITAL_MAP = {"Married-civ-spouse": "Married", "Married-AF-spouse": "Married",
               "Never-married": "Never-married", "Divorced": "Previously-married",
               "Separated": "Previously-married", "Widowed": "Previously-married",
               "Married-spouse-absent": "Previously-married"}


def modify(df):
    """SEMMA *Modify*: row-wise transformations (no statistics learned from data).

    * missing workclass / occupation / native_country -> explicit "Unknown" category
    * rare workclass levels (Without-pay, Never-worked) -> "No-pay"
    * marital_status (7 levels) -> marital_group (3 levels)
    * native_country (41 levels, 91% United-States) -> native_region (US / Non-US / Unknown)
    * capital_gain / capital_loss (extreme right skew, 92% zeros) -> log1p
    * drop fnlwgt (census sampling weight, not a personal attribute) and education
      (exactly redundant with education_num)
    """
    df = df.copy()
    for c in ["workclass", "occupation", "native_country"]:
        df[c] = df[c].fillna("Unknown")
    df["workclass"] = df["workclass"].replace({"Without-pay": "No-pay", "Never-worked": "No-pay"})
    df["marital_group"] = df["marital_status"].map(MARITAL_MAP).fillna("Unknown")
    df["native_region"] = np.select(
        [df["native_country"] == "United-States", df["native_country"] == "Unknown"],
        ["US", "Unknown"], default="Non-US")
    df["log_capital_gain"] = np.log1p(df["capital_gain"].clip(lower=0))
    df["log_capital_loss"] = np.log1p(df["capital_loss"].clip(lower=0))
    return df.drop(columns=["fnlwgt", "education", "marital_status", "native_country",
                            "capital_gain", "capital_loss"], errors="ignore")


def build_preprocessor(features=FEATURES):
    num = [f for f in NUMERIC_FEATURES if f in features]
    cat = [f for f in CATEGORICAL_FEATURES if f in features]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),  # dense: HistGB needs it
    ])


def classification_metrics(y_true, proba, threshold=0.5):
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold), "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if both else np.nan,
        "pr_auc": average_precision_score(y_true, proba) if both else np.nan,
        "brier": brier_score_loss(y_true, proba),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def group_metrics(y_true, proba, groups, threshold):
    """Per-group performance and fairness quantities.

    selection_rate = P(pred=1 | group); tpr = recall; fpr = FP / negatives.
    """
    y_true, proba, groups = np.asarray(y_true), np.asarray(proba), np.asarray(groups)
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        yt, p = y_true[m], proba[m]
        pred = p >= threshold
        neg = (yt == 0).sum()
        rows.append({
            "group": g, "n": int(m.sum()), "n_pos": int((yt == 1).sum()), "base_rate": yt.mean(),
            "selection_rate": pred.mean(),
            "tpr": (pred & (yt == 1)).sum() / max((yt == 1).sum(), 1),
            "fpr": (pred & (yt == 0)).sum() / max(neg, 1),
            "precision": (pred & (yt == 1)).sum() / max(pred.sum(), 1),
            "accuracy": (pred == yt).mean(),
            "roc_auc": roc_auc_score(yt, p) if len(np.unique(yt)) == 2 else np.nan,
            "mean_score": p.mean(),
        })
    return pd.DataFrame(rows).set_index("group").sort_values("n", ascending=False)


def fairness_summary(gm, reference=None):
    """Disparity measures from a group_metrics table.

    demographic parity ratio = min/max selection rate (the "80% rule" compares it with 0.8);
    equal opportunity difference = max-min TPR; equalized odds difference = max of the TPR
    and FPR ranges.
    """
    return {
        "demographic_parity_ratio": gm["selection_rate"].min() / gm["selection_rate"].max(),
        "demographic_parity_difference": gm["selection_rate"].max() - gm["selection_rate"].min(),
        "equal_opportunity_difference": gm["tpr"].max() - gm["tpr"].min(),
        "equalized_odds_difference": max(gm["tpr"].max() - gm["tpr"].min(),
                                         gm["fpr"].max() - gm["fpr"].min()),
        "precision_difference": gm["precision"].max() - gm["precision"].min(),
    }


def age_band(age):
    return pd.cut(age, [16, 25, 35, 45, 55, 65, 100],
                  labels=["17-25", "26-35", "36-45", "46-55", "56-65", "66+"])


def expected_calibration_error(y_true, proba, n_bins=10):
    """ECE with equal-width score bins (Guo et al., 2017): sum_b (n_b/n) * |mean(y_b) - mean(p_b)|.

    Binning by score *value* puts tied scores in the same bin (equal-frequency binning of sorted rows
    would split ties arbitrarily and report spurious error for, e.g., a constant predictor).
    """
    y_true, proba = np.asarray(y_true, dtype=float), np.asarray(proba, dtype=float)
    bins = np.minimum((proba * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(y_true[bins == b].mean() - proba[bins == b].mean())
                     for b in np.unique(bins)))


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a proportion k/n (returns (nan, nan) for n = 0)."""
    if n == 0:
        return (np.nan, np.nan)
    phat = k / n
    centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


RAW_INPUT_COLUMNS = [c for c in RAW_COLUMNS if c not in ("income", "fnlwgt", "education")]
# sex and race are not used by the deployed ("unaware") model, so they are optional for scoring
REQUIRED_SCORING_COLUMNS = [c for c in RAW_INPUT_COLUMNS if c not in SENSITIVE]

# Levels seen in the 1994 data; workclass / occupation / native_country may also be missing ("?" or blank)
ALLOWED_LEVELS = {
    "workclass": ["Federal-gov", "Local-gov", "Never-worked", "Private", "Self-emp-inc",
                  "Self-emp-not-inc", "State-gov", "Without-pay"],
    "marital_status": list(MARITAL_MAP),
    "occupation": ["Adm-clerical", "Armed-Forces", "Craft-repair", "Exec-managerial", "Farming-fishing",
                   "Handlers-cleaners", "Machine-op-inspct", "Other-service", "Priv-house-serv",
                   "Prof-specialty", "Protective-serv", "Sales", "Tech-support", "Transport-moving"],
    "relationship": ["Husband", "Not-in-family", "Other-relative", "Own-child", "Unmarried", "Wife"],
    # the 41 countries in the data, plus a generic "Other" (scored as Non-US like any non-US country)
    "native_country": ["Cambodia", "Canada", "China", "Columbia", "Cuba", "Dominican-Republic", "Ecuador",
                       "El-Salvador", "England", "France", "Germany", "Greece", "Guatemala", "Haiti",
                       "Holand-Netherlands", "Honduras", "Hong", "Hungary", "India", "Iran", "Ireland", "Italy",
                       "Jamaica", "Japan", "Laos", "Mexico", "Nicaragua", "Outlying-US(Guam-USVI-etc)", "Peru",
                       "Philippines", "Poland", "Portugal", "Puerto-Rico", "Scotland", "South", "Taiwan",
                       "Thailand", "Trinadad&Tobago", "United-States", "Vietnam", "Yugoslavia", "Other"],
}
MAY_BE_MISSING = ["workclass", "occupation", "native_country"]
NUMERIC_RANGES = {"age": (17, 90), "education_num": (1, 16), "hours_per_week": (1, 99),
                  "capital_gain": (0, 99999), "capital_loss": (0, 4356)}   # observed ranges in the data


def missing_input_columns(df):
    """Columns required for scoring that are absent (fnlwgt, education, sex, race are optional)."""
    return [c for c in REQUIRED_SCORING_COLUMNS if c not in df.columns]


def _normalise(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(".", "_").replace("-", "_") for c in df.columns]
    for c in df.select_dtypes(object):
        df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df.replace({"?": np.nan, "": np.nan})


def validate_input(df):
    """Return a list of human-readable problems (empty list = valid). Checked before any transformation."""
    df = _normalise(df)
    missing = missing_input_columns(df)
    if missing:
        return [f"The file is missing required columns: {missing}"]
    if df.empty:
        return ["The file contains no rows."]
    problems = []
    for col, (lo, hi) in NUMERIC_RANGES.items():
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.isna() | (values < lo) | (values > hi) | (values.round() != values)
        if bad.any():
            problems.append(f"{col}: {int(bad.sum())} row(s) missing, non-integer or outside [{lo}, {hi}]")
    for col, levels in ALLOWED_LEVELS.items():
        values = df[col]
        unknown = values.notna() & ~values.isin(levels)
        if unknown.any():
            problems.append(f"{col}: unknown level(s) {sorted(values[unknown].astype(str).unique())[:5]}")
        if col not in MAY_BE_MISSING and values.isna().any():
            problems.append(f"{col}: {int(values.isna().sum())} missing value(s)")
    # Consistency rule observed without exception in the data: all 14,761 Husband/Wife records are
    # Married-civ-spouse or Married-AF-spouse (never spouse-absent or unmarried)
    spouse = df["relationship"].isin(["Husband", "Wife"]) & df["marital_status"].notna() \
        & ~df["marital_status"].isin(["Married-civ-spouse", "Married-AF-spouse"])
    if spouse.any():
        problems.append(f"{int(spouse.sum())} row(s) with relationship Husband/Wife but marital_status not "
                        f"Married-civ-spouse / Married-AF-spouse")
    return problems


def prepare_for_scoring(df):
    """Validate and normalise a raw scoring input (Kaggle or UCI style names, '?' markers), then apply modify()."""
    problems = validate_input(df)
    if problems:
        raise ValueError("Invalid input. " + " | ".join(problems))
    df = _normalise(df)
    for col in NUMERIC_RANGES:
        df[col] = pd.to_numeric(df[col])
    return modify(df)
