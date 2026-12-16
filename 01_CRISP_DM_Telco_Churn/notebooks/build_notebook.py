"""Builds 01_CRISP_DM_Telco_Churn.ipynb from the cell definitions below.

The notebook embeds src/telco_churn.py verbatim so it is self-contained on
Google Colab, while the app and tests import the very same file.
Run:  python notebooks/build_notebook.py   (from the project folder)
"""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

HERE = Path(__file__).resolve().parent
SRC = (HERE.parent / "src" / "telco_churn.py").read_text(encoding="utf-8")
OBS = {}  # observations written after inspecting executed results
obs_file = HERE / "observations.md"
if obs_file.exists():
    key = None
    for line in obs_file.read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith("@@"):
            key = line[2:].strip()
            OBS[key] = ""
        elif key:
            OBS[key] += line

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip()))


def obs(key):
    text = OBS.get(key, "").strip()
    md("#### Results and observations\n\n" + (text or "_Pending: written after the "
                                                     "first full execution._"))


# --------------------------------------------------------------------------- intro
md("""
# Predicting Customer Churn with CRISP-DM
### IBM Telco Customer Churn: a complete, phase-by-phase CRISP-DM project

**Research question.** *Can we identify customers likely to leave a
telecommunications provider and generate actionable retention recommendations?*

**Dataset.** IBM Telco Customer Churn (Kaggle: `blastchar/telco-customer-churn`;
public copy: IBM GitHub `telco-customer-churn-on-icp4d`). It has 7,043 customers
and 21 columns: demographics, account information, subscribed services, charges
and the churn label (left within the last month).

**Methodology.** CRISP-DM (Cross-Industry Standard Process for Data Mining;
Chapman et al., 2000) has six phases: Business Understanding, Data
Understanding, Data Preparation, Modeling, Evaluation, Deployment. The process
is iterative: findings in one phase can send us back to an earlier one. Each phase
below follows the same template:

| Item | Content |
|---|---|
| Purpose | Why the phase exists in CRISP-DM |
| Subtasks | The standard CRISP-DM generic tasks for the phase |
| What was done / Why | Actions and justification |
| Code & evidence | Executable cells and their real outputs |
| Results & observations | Interpretation of the actual outputs |
| Problems & resolutions | Issues met and how they were handled |
| Completion criteria | Checks that show the phase is finished |
| Limitations | What remains imperfect |

**How to run.** Run all cells top to bottom (Colab: *Runtime → Run all*). The
data is downloaded automatically. Kaggle API and manual upload are alternatives
(see Section 0).
""")

md("""
## 0. Setup and data acquisition

Three ways to get the data (set `DATA_SOURCE` below):

1. **`"auto"` (default).** The file is downloaded from the public IBM GitHub copy.
   If a Kaggle token is already configured, the Kaggle API is used first.
2. **`"kaggle"` (Colab).** You upload your own `kaggle.json`
   (Kaggle → Settings → API → *Create New Token*). It is moved to `~/.kaggle/` with
   permissions 600. **Never commit this file**; it is listed in `.gitignore`.
3. **`"upload"` (Colab).** You upload `WA_Fn-UseC_-Telco-Customer-Churn.csv`
   downloaded manually from Kaggle.

Locally, you can also drop the CSV into `data/` as `Telco-Customer-Churn.csv`.
""")

code("""
import sys, os, json, shutil, subprocess, warnings, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.exceptions import UndefinedMetricWarning
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)  # dummy model has no positive predictions
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"            # silence the same in CV worker processes
IN_COLAB = "google.colab" in sys.modules
PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR, FIG_DIR, MODEL_DIR = (PROJECT_DIR / d for d in ("data", "figures", "models"))
for d in (DATA_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 100

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight")
    plt.show()

print("Python", platform.python_version(), "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__)
print("Colab:", IN_COLAB, "| project dir:", PROJECT_DIR)
""")

md("""
### Project code module
The cell below holds the reusable functions: data download, cleaning, feature
construction, preprocessing and metrics. It is an exact copy of
`src/telco_churn.py`, which the Streamlit app, the batch scorer and the unit tests
also use. Training and serving therefore apply identical transformations.
""")
code(SRC)

code("""
DATA_SOURCE = "auto"   # "auto" | "kaggle" | "upload"

if IN_COLAB and DATA_SOURCE == "kaggle":
    from google.colab import files
    files.upload()                                   # select your kaggle.json
    kdir = Path.home() / ".kaggle"; kdir.mkdir(exist_ok=True)
    shutil.move("kaggle.json", kdir / "kaggle.json"); os.chmod(kdir / "kaggle.json", 0o600)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
elif IN_COLAB and DATA_SOURCE == "upload":
    from google.colab import files
    uploaded = files.upload()                        # select the Telco CSV
    name = next(iter(uploaded))
    (DATA_DIR / DATA_FILE).write_bytes(uploaded[name])

import hashlib
from datetime import datetime, timezone
csv_path = get_data(DATA_DIR)
raw = load_raw(csv_path)
md5 = hashlib.md5(csv_path.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest()
print("Loaded", csv_path.name, "->", raw.shape)
print(f"Size {csv_path.stat().st_size:,} bytes | MD5 (LF line endings) {md5} | checked {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
print("Reference MD5 of the IBM GitHub copy used for the reported results: 3b0bfab28a8101b4e4fdd08025a5c235 (see data/README.md)")
""")

# --------------------------------------------------------------------------- phase 1
md("""
---
## Phase 1: Business Understanding

**Purpose.** Turn a business concern (customers leaving) into a well-defined
data mining problem with measurable success criteria, *before* looking at models.

**Subtasks (CRISP-DM 1.0).** 1.1 Determine business objectives · 1.2 Assess the
situation (inventory of resources; requirements, assumptions and constraints;
risks and contingencies; terminology; costs and benefits) · 1.3 Determine data
mining goals and success criteria · 1.4 Produce a project plan.

### 1.1 Business objectives
* **Background.** A subscription telecom loses recurring revenue when customers
  cancel. Retaining existing customers is widely reported to be cheaper than
  acquiring new ones (e.g. Verbeke et al., 2011; we did not verify this for this
  operator), so the retention team wants to contact at-risk customers *before*
  they leave.
* **Primary objective.** Rank current customers by churn risk so that a
  retention campaign with a limited budget reaches as many future churners as
  possible.
* **Secondary objective.** Explain *why* customers churn so that the business can
  fix root causes: contract structure, pricing, service quality, billing.
* **Business success criterion.** A targeted campaign based on the model gives
  higher expected net value than contacting everyone, contacting no one, or
  random targeting, under the stated economic assumptions.

### 1.2 Situation assessment
| Aspect | Assessment |
|---|---|
| Resources | One public CSV snapshot (7,043 customers); Python/scikit-learn; a laptop. No access to live CRM, call logs or network-quality data. |
| Requirements | Interpretable drivers; probabilities usable for ranking; a simple scoring tool for retention staff. |
| Assumptions | The snapshot is representative of the current customer base. The `Churn` label (left within the last month) is accurate. Features are known *before* the churn decision. |
| Constraints | No timestamps, so a true out-of-time validation is impossible. The data is fictional (IBM sample), so results show the method and are not real market facts. |
| Risks / contingencies | Class imbalance (about 1 in 4 churn) could make accuracy misleading, so we use PR-AUC, recall and F1. Possible leakage through post-churn fields: checked in Phase 3. |
| Terminology | *Churner*: `Churn = Yes`. *Precision*: share of targeted customers who would really churn. *Recall*: share of all churners we reach. |

**Costs and benefits (explicit assumptions, not data).** No campaign
economics are in the dataset, so we state illustrative assumptions and use
them only to choose a decision threshold and compare policies:
contacting a customer costs **$50** (discount/agent time); a contacted would-be
churner is retained with probability **30%**; a retained churner is worth
**$500** (a few months of margin). The analysis is repeated under other
assumptions in Phase 5 (sensitivity analysis).

### 1.3 Data mining goals and success criteria
* **Data mining goal.** A binary classifier that estimates $P(\\text{churn}=1 \\mid x)$ for
  each customer from the demographic, account and service attributes.
* **Technical success criteria (set before modeling):**
  1. Held-out **ROC-AUC ≥ 0.80** and **PR-AUC ≥ 2 × prevalence (≈ 0.53)**. The PR-AUC of
     a random ranker equals the churn rate, about 0.27.
  2. Beats a majority-class baseline and a simple logistic regression
     baseline on PR-AUC, or, if it does not, the simpler model is chosen.
  3. At the operating threshold, **recall ≥ 0.70** (the campaign reaches most churners).
  4. No target leakage; all preprocessing is fitted on training data only.

### 1.4 Project plan
| Step | Phase | Output | Tools / techniques (initial assessment) | Depends on | Iteration point |
|---|---|---|---|---|---|
| 1 | Data Understanding | Data quality report, EDA figures | pandas, seaborn, χ²/Cramér's V | data download | Quality issues → revisit assumptions (Phase 1) |
| 2 | Data Preparation | Cleaning + feature functions, stratified train/test split | pandas, scikit-learn `Pipeline` | 1 | New EDA facts → revise features |
| 3 | Modeling | Dummy, logistic regression, random forest, gradient boosting; 5-fold CV tuning | scikit-learn `GridSearchCV` | 2 | Poor CV or grid-edge optima → back to Phase 3 or widen the grids |
| 4 | Evaluation | Held-out metrics, CIs, profit analysis, drivers, recommendations | bootstrap, permutation importance | 3 | Criteria not met → back to Phase 1 / 3 |
| 5 | Deployment | Saved pipeline, Streamlit app, batch scorer, monitoring plan | joblib, Streamlit, pytest | 4 | Drift / pilot results → new CRISP-DM cycle |
""")

code("""
# Business assumptions are stored as variables so every later phase uses the same values.
BUSINESS = {"contact_cost": 50.0, "success_rate": 0.30, "value_saved": 500.0}
SUCCESS_CRITERIA = {"min_roc_auc": 0.80, "min_pr_auc_over_prevalence": 2.0, "min_recall": 0.70}
breakeven_precision = BUSINESS["contact_cost"] / (BUSINESS["success_rate"] * BUSINESS["value_saved"])
print("Business assumptions:", BUSINESS)
print(f"Break-even precision: contacting a customer pays off on average when "
      f"P(churn) > {breakeven_precision:.3f}")
""")

md("""
#### Results and observations (Phase 1)
The output above confirms the coded assumptions and the derived break-even probability of 0.333. This number is used
three times later: as a sanity check for the empirically chosen threshold (Phase 4), in the sensitivity grid
(Phase 5), and to explain why expensive, rarely successful offers should not be sent at all.

**Break-even reasoning.** Contacting a customer with churn probability $p$ has
expected value $p \\cdot 0.30 \\cdot 500 - 50$. This is positive when $p > 1/3$. If the model were
calibrated around that value, the optimal threshold would be near 0.33. We do not assume
calibration: the threshold is chosen empirically on out-of-fold training predictions (Phase 4),
and calibration is measured in Phase 5.

**Problems & resolutions.** The dataset has no cost or campaign data. We
resolved this by stating explicit assumptions and testing their sensitivity
instead of presenting them as facts.

**Completion criteria.** ✔ Objectives, situation, data mining goals,
measurable success criteria and plan are documented. ✔ Assumptions are encoded as
variables (above).

**Limitations.** The economic parameters are illustrative. A real project would get
them from the finance and retention teams and from past campaign results.
""")

# --------------------------------------------------------------------------- phase 2
md("""
---
## Phase 2: Data Understanding

**Purpose.** Get familiar with the data, find quality problems early and form
first hypotheses about churn drivers.

**Subtasks.** 2.1 Collect initial data · 2.2 Describe data · 2.3 Explore data ·
2.4 Verify data quality. *Order used here:* 2.4 is run before 2.3, because exploration
needs `TotalCharges` as a number, and the quality check is what shows how to convert it safely.

**Scope note.** Phase 2 is *descriptive* and uses all 7,043 rows, as CRISP-DM's Data Understanding
does before any partitioning. No modeling choice is tuned on these statistics. The one design
decision that cites them (keeping `gender`) is re-checked on the training split alone in Phase 3.

| Initial data collection report | |
|---|---|
| Source actually used | IBM GitHub copy `telco-customer-churn-on-icp4d/data/Telco-Customer-Churn.csv` (`DATA_SOURCE="auto"`, no Kaggle token on the build machine) |
| Equivalent source | Kaggle `blastchar/telco-customer-churn`, file `WA_Fn-UseC_-Telco-Customer-Churn.csv`, with the same 7,043 × 21 content |
| Retrieved | 2026-12-15; file size and MD5 are printed in Section 0 |
| Problems met | None in retrieval. Format problems are listed in 2.4. |
""")

md("### 2.1 Collect initial data / 2.2 Describe data")
code("""
print("Source:", csv_path, "| shape:", raw.shape)
display(raw.head())
desc = pd.DataFrame({"dtype": raw.dtypes.astype(str), "n_unique": raw.nunique(),
                     "example": raw.iloc[0]})
display(desc)
""")
code("""
display(raw.describe().T)
print("Target distribution:")
display(raw[TARGET].value_counts().to_frame("count").assign(
    share=lambda t: (t["count"] / t["count"].sum()).round(4)))
""")

md("### 2.4 Verify data quality (run before 2.3, see note above)")
code("""
tc_numeric = pd.to_numeric(raw["TotalCharges"], errors="coerce")
quality = {
    "rows": len(raw),
    "duplicate customerID": int(raw[ID_COL].duplicated().sum()),
    "fully duplicated rows (incl. ID)": int(raw.duplicated().sum()),
    "rows identical apart from ID": int(raw.drop(columns=ID_COL).duplicated().sum()),
    "explicit NaN cells": int(raw.isna().sum().sum()),
    "TotalCharges not numeric": int(tc_numeric.isna().sum()),
    "...of which tenure == 0": int((tc_numeric.isna() & (raw.tenure == 0)).sum()),
    "customers with tenure == 0": int((raw.tenure == 0).sum()),
    "negative charges": int((raw.MonthlyCharges < 0).sum()),
}
display(pd.Series(quality, name="value").to_frame())
print("Rows with non-numeric TotalCharges:")
display(raw.loc[tc_numeric.isna(), [ID_COL, "tenure", "MonthlyCharges", "TotalCharges", TARGET]])

# Consistency check 1: 'No internet service' must coincide with InternetService == 'No'
internet_dep = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies"]
inconsistent = sum(((raw[c] == "No internet service") != (raw.InternetService == "No")).sum()
                   for c in internet_dep)
phone_incons = ((raw.MultipleLines == "No phone service") != (raw.PhoneService == "No")).sum()
# Duplicate *profiles* (all attributes except ID and label) and label conflicts among them
attrs = [c for c in raw.columns if c not in (ID_COL, TARGET)]
dup_prof = raw[raw.duplicated(attrs, keep=False)]
conflict_groups = dup_prof.groupby(attrs)[TARGET].nunique().gt(1).sum()
print(f"Rows sharing their full attribute profile with another row: {len(dup_prof)} "
      f"in {dup_prof.groupby(attrs).ngroups} groups; groups with conflicting Churn labels: {conflict_groups}")
print("Inconsistent internet-dependent values:", inconsistent, "| phone:", phone_incons)

# Consistency check 2: TotalCharges should be roughly tenure * MonthlyCharges
ratio = tc_numeric / (raw.tenure * raw.MonthlyCharges)
print("TotalCharges / (tenure*MonthlyCharges): median %.3f, 1st-99th pct [%.2f, %.2f]"
      % (ratio.median(), ratio.quantile(.01), ratio.quantile(.99)))
""")

md("### 2.3 Explore data")
code("""
df_eda = prepare(raw)   # type fixes needed for plotting (same function used later)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
df_eda[TARGET].map({0: "Stayed", 1: "Churned"}).value_counts().plot.bar(
    ax=axes[0], color=["#4C72B0", "#DD8452"], rot=0)
axes[0].set_title("Class balance"); axes[0].set_ylabel("customers")
for ax, col in zip(axes[1:], ["tenure", "MonthlyCharges"]):
    sns.histplot(data=df_eda, x=col, hue=TARGET, bins=30, stat="density",
                 common_norm=False, element="step", ax=ax)
    ax.set_title(f"{col} by churn (density)")
savefig("p2_target_tenure_charges")
""")
code("""
cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Partner",
            "Dependents", "gender", "StreamingTV", "PhoneService"]
fig, axes = plt.subplots(3, 4, figsize=(18, 11))
for ax, col in zip(axes.ravel(), cat_cols):
    rates = df_eda.groupby(col)[TARGET].agg(["mean", "size"]).sort_values("mean")
    ax.barh(rates.index.astype(str), rates["mean"], color="#DD8452")
    ax.axvline(df_eda[TARGET].mean(), color="k", ls="--", lw=1)
    for i, (m, n) in enumerate(zip(rates["mean"], rates["size"])):
        ax.text(m + 0.01, i, f"{m:.0%} (n={n})", va="center", fontsize=8)
    ax.set_xlim(0, 0.75); ax.set_title(col)
fig.suptitle("Churn rate by category (dashed line = overall churn rate)", y=1.0)
savefig("p2_churn_rate_by_category")
""")
code("""
# Strength of association with churn: Cramer's V (function cramers_v from the project module)
assoc = pd.DataFrame([(c, *cramers_v(df_eda[c], df_eda[TARGET])) for c in CATEGORICAL_FEATURES],
                     columns=["feature", "cramers_v", "p_value"]).sort_values("cramers_v", ascending=False)
display(assoc.round(4))
print("Spearman rho(num_services, churn) = %.4f" % df_eda[["num_services", TARGET]].corr("spearman").iloc[0, 1])
print("Median tenure (months) by churn:", df_eda.groupby(TARGET)["tenure"].median().to_dict(),
      "| Spearman rho(tenure, churn) = %.3f" % df_eda[["tenure", TARGET]].corr("spearman").iloc[0, 1])

num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "avg_monthly_spend", TARGET]
plt.figure(figsize=(7, 5.5))
sns.heatmap(df_eda[num_cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", center=0)
plt.title("Spearman correlation: numeric features and churn")
savefig("p2_numeric_correlation")
""")
code("""
# Interaction worth knowing for the recommendations: contract x tenure band
df_eda["tenure_band"] = pd.cut(df_eda.tenure, [-1, 6, 12, 24, 48, 72],
                               labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
pivot = df_eda.pivot_table(index="Contract", columns="tenure_band", values=TARGET,
                           aggfunc="mean", observed=False)
plt.figure(figsize=(8, 3.2))
sns.heatmap(pivot, annot=True, fmt=".0%", cmap="Oranges")
plt.title("Churn rate by contract type and tenure (months)")
savefig("p2_contract_tenure_heatmap")
""")
obs("p2")
md("""
**Problems & resolutions.** (1) `TotalCharges` is read as text because of 11
blank strings. The quality check shows all 11 belong to customers with
`tenure == 0`, so the values are *structurally* missing (not yet billed), not
randomly missing. They are fixed in Phase 3. (2) 22 rows are identical apart
from `customerID`. Each has a different ID, and such profiles (e.g. new
customers on the same plan) can really occur, so they are kept. Removing them
would bias the data towards rarer profiles. A wider check (above) counts rows that share
their *attribute* profile (excluding the label). Some of those groups have *conflicting* churn
labels, which is irreducible noise: no model can classify both members correctly. Because the
split is random, a few test customers have an attribute-identical twin in the training set
(counted in Phase 3). This is a property of the population, not leakage of the same customer. (3) "No internet service" levels
are redundant with `InternetService == "No"`. The consistency check finds
zero contradictions, so they are kept as categories. One-hot encoding handles
the redundancy without loss.

**Completion criteria.** ✔ Data collected and described. ✔ Quality report with
counts. ✔ Target imbalance quantified. ✔ Univariate and bivariate exploration with
figures. ✔ Hypotheses formed for modeling.

**Limitations.** This is a cross-sectional snapshot with no dates, so we cannot
study churn timing, seasonality or the order of events. Associations here are not causal.
""")

# --------------------------------------------------------------------------- phase 3
md("""
---
## Phase 3: Data Preparation

**Purpose.** Build the final modeling dataset from the raw data in a reproducible
way that cannot leak information from the test set.

**Subtasks.** 3.1 Select data · 3.2 Clean data · 3.3 Construct data · 3.4 Integrate
data · 3.5 Format data. In addition, as a design decision for this project: create
the train/test partition.

| Subtask | Decision | Justification |
|---|---|---|
| 3.1 Select | Drop `customerID`. Keep all 19 attributes, including `gender` (see below). | The ID is an arbitrary key with no predictive meaning and could only cause overfitting. |
| 3.2 Clean | Blank `TotalCharges` → 0 for the 11 tenure-0 customers (a blank with tenure > 0, which never occurs in the data but could occur at scoring time, → tenure × MonthlyCharges). `SeniorCitizen` 0/1 → No/Yes. `Churn` → 1/0. | Missingness is structural (not yet billed), so 0 is the true value, not an imputation guess. |
| 3.3 Construct | `num_services` (count of subscribed services); `avg_monthly_spend` = TotalCharges/tenure. | `num_services` summarises engagement. Its relationship with churn is *non-monotonic* (computed below: about 11% churn with 1 service, about 45% with 3, about 5% with 9), so it is mainly useful to tree models. `avg_monthly_spend` vs `MonthlyCharges` captures price changes over a customer's life. Both are row-wise, so no leakage. |
| 3.4 Integrate | Not applicable: there is a single source table. | Documented for completeness. |
| 3.5 Format | One-hot encoding of categoricals, standardisation of numerics, inside a scikit-learn `Pipeline`. | Encoders and scalers are fitted only on training folds, which prevents leakage during CV and testing. |
| Partition | Stratified 80/20 train/test split, `random_state=42`, done **before** any fitting. | The test set gives an unbiased final estimate. Stratification keeps the 26.5% churn rate in both parts. |

**Why keep `gender`?** EDA shows no detectable association (Cramér's V ≈ 0.01, p = 0.47, re-checked on the training split below).
We keep it to measure that it carries no signal (Phase 5 importance). The
deployed recommendations do not use it. Removing protected attributes does not
by itself guarantee fairness, but this is a pricing/retention context where
gender should not drive offers. We discuss this in Limitations.
""")
code("""
from sklearn.model_selection import train_test_split

data = prepare(raw)                      # 3.2 clean + 3.3 construct (row-wise only)
X = data[FEATURES]                       # 3.1 select (customerID and target excluded)
y = data[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

split_summary = pd.DataFrame({
    "rows": [len(X_train), len(X_test)],
    "churn_rate": [y_train.mean(), y_test.mean()],
}, index=["train", "test"])
display(split_summary.round(4))
print("Features used (%d):" % len(FEATURES), FEATURES)
""")
code("""
# Evidence: preparation worked and no leakage paths exist
checks = {
    "no missing values in X": int(X.isna().sum().sum()) == 0,
    "TotalCharges numeric": pd.api.types.is_numeric_dtype(X["TotalCharges"]),
    "customerID not a feature": ID_COL not in FEATURES,
    "target not a feature": TARGET not in FEATURES,
    "train/test indices disjoint": len(set(X_train.index) & set(X_test.index)) == 0,
    "all rows retained": len(X_train) + len(X_test) == len(raw),
    "tenure-0 rows have TotalCharges 0": bool((data.loc[data.tenure == 0, "TotalCharges"] == 0).all()),
}
display(pd.Series(checks, name="passed").to_frame())
assert all(checks.values())

pre = build_preprocessor().fit(X_train)            # fitted on TRAIN only, for inspection
print("Encoded design-matrix width:", pre.transform(X_train.head()).shape[1], "columns")
display(data[["tenure", "MonthlyCharges", "TotalCharges", "num_services", "avg_monthly_spend"]]
        .describe().T.round(2))
print("Churn rate by constructed feature num_services (evidence for the non-monotonic relation):")
display(data.groupby("num_services")[TARGET].agg(churn_rate="mean", customers="size").round(3).T)
print("Spearman rho(tenure, TotalCharges) = %.3f" % data[["tenure", "TotalCharges"]].corr("spearman").iloc[0, 1])
v, pv = cramers_v(X_train["gender"], y_train)
print(f"gender vs churn on TRAINING split only: Cramer's V = {v:.4f}, p = {pv:.3f}")
twins = X_test.merge(X_train.drop_duplicates(), how="inner", on=FEATURES)
print("Test customers with an attribute-identical twin in train:", len(twins), f"({len(twins)/len(X_test):.1%})")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
nsv = data.groupby("num_services")[TARGET].mean()
axes[0].plot(nsv.index, nsv.values, "o-", color="#DD8452"); axes[0].set(xlabel="num_services (constructed)", ylabel="churn rate", title="Constructed feature: non-monotonic churn relation")
for part, frame in [("train", X_train), ("test", X_test)]:
    sns.kdeplot(frame["tenure"], ax=axes[1], label=part, cut=0)
axes[1].set_title("Partition check: tenure distribution, train vs test"); axes[1].legend()
savefig("p3_prepared_features_and_split")
""")
md("""
#### Results and observations (Phase 3)
* The split preserves the churn rate exactly (0.2654 in train and test). All 7 preparation checks pass, and the encoded
  design matrix has 48 columns.
* `num_services` is clearly non-monotonic (table and left figure), which justifies keeping it for the tree models.
* On the training split alone, gender shows no detectable association with churn (V = 0.002, p = 0.87). This confirms
  the full-data EDA without using test rows.
* 13 test customers (0.9%) have an attribute-identical twin in train. Such rows are easier to predict, but the effect on
  overall metrics is bounded by 0.9% of the test set.
* Train and test tenure distributions overlap (right figure).

**Problems & resolutions.** `TotalCharges` is almost collinear with
`tenure × MonthlyCharges` (Spearman ρ ≈ 0.89 with tenure). This is harmless for
trees and for prediction. With logistic regression it makes individual
coefficients less stable, so we interpret LR coefficients with caution and
rely on permutation importance for driver analysis (Phase 5). We also
considered SMOTE oversampling but rejected it. Resampling changes the class prior the model
learns, so its predicted probabilities would no longer estimate real churn rates. The profit-based
threshold relies on those probabilities. Class weighting (a tuned option) and threshold
optimisation deal with the imbalance without creating synthetic customers.

**Temporal validity / leakage caveat.** All the automated checks pass, but one leakage risk
*cannot* be ruled out with this data. The snapshot has no timestamps. For churners, `tenure`,
`TotalCharges` and possibly `Contract` and the service fields describe the account *at exit*; for
active customers they describe it *to date*. If an attribute was changed as part of leaving (e.g.
services cancelled before the contract ended), the model could learn a consequence of churn
rather than a precursor. In deployment every feature is measured on still-active customers, so
real-world performance may be lower than reported. The correct check is a time-stamped
extract where features are frozen some months *before* the churn label. **Our claim is therefore
"no leakage detectable with the available data", not "no leakage".**

**Completion criteria.** ✔ All automated checks above pass (assertion). ✔ The final
feature list is documented. ✔ Stratified split preserves the churn rate. ✔ Preprocessing
is packaged so it can be fitted only on training data.

**Limitations.** The engineered features are simple. Richer behavioural features
(usage trends, complaints, network outages) are not available in this dataset.
""")

# --------------------------------------------------------------------------- phase 4
md("""
---
## Phase 4: Modeling

**Purpose.** Select and train candidate modeling techniques and tune them under
a sound test design.

**Subtasks.** 4.1 Select modeling techniques · 4.2 Generate test design · 4.3 Build
models · 4.4 Assess models.

### 4.1 Modeling techniques
| Model | Role | Why |
|---|---|---|
| `DummyClassifier` (prior) | Naive baseline | Lower bound: it predicts the class prior. PR-AUC equals the churn rate. |
| Logistic regression | **Required baseline** | Linear and interpretable. It directly models log-odds (calibration is measured in Phase 5, not assumed). Strong on tabular data with one-hot features. |
| Random forest | Tree ensemble (bagging) | Captures non-linearities and interactions (e.g. contract × tenure), robust to scaling. |
| Histogram gradient boosting | Tree ensemble (boosting) | Usually the strongest tabular learner. Tests whether extra complexity pays off. |

### 4.2 Test design
* The 20% test set stays **locked** until Phase 5.
* On the 80% training set: **stratified 5-fold cross-validation** with grid search
  over small, pre-declared hyperparameter grids.
* **Selection metric: PR-AUC (average precision).** The positive class is the
  minority and the business cares about how pure the top of the ranking is. ROC-AUC,
  F1, precision and recall are recorded as well.
* **Selection rule (declared in advance):** choose the model with the highest mean
  CV PR-AUC. *If a more complex model is within one standard deviation of
  logistic regression, prefer logistic regression* (parsimony and
  interpretability).
* **Decision threshold:** chosen on *out-of-fold* training predictions to
  maximise expected campaign profit (Phase 1 assumptions). The test set is never
  used for any choice.
""")
code("""
import time
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1",
           "precision": "precision", "recall": "recall"}

candidates = {
    "Dummy (prior)": (DummyClassifier(strategy="prior"), {}),
    "Logistic regression": (LogisticRegression(max_iter=2000),
        {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [1, 5, 20],
         "clf__class_weight": [None, "balanced"]}),
    "Gradient boosting": (HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__learning_rate": [0.03, 0.1], "clf__max_leaf_nodes": [7, 15, 31],
         "clf__l2_regularization": [0.0, 1.0]}),
}

searches, rows = {}, []
for name, (est, grid) in candidates.items():
    t0 = time.time()
    pipe = Pipeline([("pre", build_preprocessor()), ("clf", est)])
    gs = GridSearchCV(pipe, grid or {"clf__strategy": ["prior"]}, scoring=scoring,
                      refit="pr_auc", cv=cv, n_jobs=-1)
    gs.fit(X_train, y_train)
    searches[name] = gs
    i = gs.best_index_
    r = {"model": name, "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
         "n_configs": len(gs.cv_results_["params"]), "fit_seconds": round(time.time() - t0, 1)}
    for m in scoring:
        r[f"cv_{m}"] = gs.cv_results_[f"mean_test_{m}"][i]
        r[f"cv_{m}_sd"] = gs.cv_results_[f"std_test_{m}"][i]
    rows.append(r)

cv_table = pd.DataFrame(rows).set_index("model")
display(cv_table[["cv_pr_auc", "cv_pr_auc_sd", "cv_roc_auc", "cv_roc_auc_sd", "cv_f1",
                  "cv_precision", "cv_recall", "n_configs", "fit_seconds"]].round(4))
with pd.option_context("display.max_colwidth", None):
    display(cv_table[["best_params"]])
""")
code("""
# Apply the pre-declared selection rule
lr_mean, lr_sd = cv_table.loc["Logistic regression", ["cv_pr_auc", "cv_pr_auc_sd"]]
best_name = cv_table["cv_pr_auc"].idxmax()
if best_name != "Logistic regression" and cv_table.loc[best_name, "cv_pr_auc"] - lr_mean <= lr_sd:
    print(f"{best_name} is best (PR-AUC {cv_table.loc[best_name, 'cv_pr_auc']:.4f}) but within one SD "
          f"({lr_sd:.4f}) of logistic regression ({lr_mean:.4f}) -> parsimony rule selects logistic regression")
    selected_name = "Logistic regression"
else:
    selected_name = best_name
print("SELECTED MODEL:", selected_name)

# Supporting evidence (not part of the rule): PAIRED fold-wise differences on identical folds.
# Corrected resampled t-test (Nadeau & Bengio, 2003): var * (1/k + n_test/n_train).
from scipy import stats
def fold_scores(name):
    gs = searches[name]; i = gs.best_index_
    return np.array([gs.cv_results_[f"split{k}_test_pr_auc"][i] for k in range(cv.get_n_splits())])
k = cv.get_n_splits(); ratio = 1 / (k - 1)
paired = []
for name in ["Random forest", "Gradient boosting"]:
    d = fold_scores(name) - fold_scores("Logistic regression")
    se_naive = d.std(ddof=1) / np.sqrt(k)
    se_corr = np.sqrt(d.var(ddof=1) * (1 / k + ratio))
    t = d.mean() / se_corr
    paired.append({"comparison": f"{name} - LR", "mean_diff": d.mean(), "fold_diffs": np.round(d, 4).tolist(),
                   "SE (naive)": se_naive, "SE (corrected)": se_corr, "t (corrected)": t,
                   "p (two-sided, df=4)": 2 * stats.t.sf(abs(t), k - 1)})
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame(paired).set_index("comparison").round(4))

fig, ax = plt.subplots(figsize=(8, 3.5))
plot_t = cv_table.drop(index="Dummy (prior)")
ax.errorbar(plot_t["cv_pr_auc"], plot_t.index, xerr=plot_t["cv_pr_auc_sd"], fmt="o", capsize=4, label="PR-AUC")
ax.errorbar(plot_t["cv_roc_auc"], plot_t.index, xerr=plot_t["cv_roc_auc_sd"], fmt="s", capsize=4, label="ROC-AUC")
ax.axvline(y_train.mean(), color="grey", ls=":", label="PR-AUC of random ranker")
ax.set_xlabel("5-fold CV score (mean ± 1 SD)"); ax.legend(loc="lower left"); ax.set_title("Cross-validated model comparison")
savefig("p4_cv_comparison")
""")
code("""
# Threshold selection on OUT-OF-FOLD training predictions (test set untouched).
# Every candidate gets its own profit-optimal threshold so the Phase 5 comparison is fair.
grid_t = np.round(np.arange(0.05, 0.91, 0.01), 2)
oof_all, thresholds = {}, {"Dummy (prior)": 0.5}
for name in ["Logistic regression", "Random forest", "Gradient boosting"]:
    oof_all[name] = cross_val_predict(searches[name].best_estimator_, X_train, y_train,
                                      cv=cv, method="predict_proba")[:, 1]
    prof = [expected_profit(y_train, oof_all[name], t, **BUSINESS) for t in grid_t]
    thresholds[name] = float(grid_t[int(np.argmax(prof))])
print("Profit-optimal OOF thresholds per model:", thresholds)

selected_pipe = searches[selected_name].best_estimator_
oof = oof_all[selected_name]
thr_table = pd.DataFrame([{**classification_metrics(y_train, oof, t),
                           "profit": expected_profit(y_train, oof, t, **BUSINESS)} for t in grid_t])
THRESHOLD = thresholds[selected_name]
best_f1_t = float(thr_table.loc[thr_table.f1.idxmax(), "threshold"])
print(f"{selected_name}: profit-maximising threshold {THRESHOLD:.2f} | F1-maximising {best_f1_t:.2f}")
display(thr_table.set_index("threshold").loc[sorted({0.2, 0.3, THRESHOLD, best_f1_t, 0.5, 0.6}),
        ["precision", "recall", "f1", "profit"]].round(3))

fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(thr_table.threshold, thr_table.precision, label="precision")
ax1.plot(thr_table.threshold, thr_table.recall, label="recall")
ax1.plot(thr_table.threshold, thr_table.f1, label="F1")
ax1.set_xlabel("decision threshold"); ax1.set_ylabel("score")
ax2 = ax1.twinx(); ax2.plot(thr_table.threshold, thr_table.profit, "k--", label="expected profit")
ax2.set_ylabel("expected profit on training OOF ($)")
ax1.axvline(THRESHOLD, color="red", lw=1)
ax1.legend(loc="center right"); ax1.set_title(f"Threshold selection for {selected_name} (red = chosen {THRESHOLD:.2f})")
savefig("p4_threshold_selection")
""")
code("""
# Interpretability of the logistic regression baseline (coefficients on standardised/one-hot features)
lr_pipe = searches["Logistic regression"].best_estimator_
names = lr_pipe.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(lr_pipe.named_steps["clf"].coef_[0], index=names).sort_values()
top = pd.concat([coefs.head(8), coefs.tail(8)])
plt.figure(figsize=(8, 5.5))
top.plot.barh(color=np.where(top > 0, "#DD8452", "#4C72B0"))
plt.title("Logistic regression: largest coefficients (log-odds; + raises churn risk)")
savefig("p4_lr_coefficients")
# With full (non-dropped) one-hot coding + L2 penalty, single level coefficients have no reference
# category. Only CONTRASTS between levels of the same variable are interpretable log-odds ratios.
contrasts = {
    "Contract: Month-to-month vs Two year": coefs["cat__Contract_Month-to-month"] - coefs["cat__Contract_Two year"],
    "Contract: One year vs Two year": coefs["cat__Contract_One year"] - coefs["cat__Contract_Two year"],
    "Internet: Fiber optic vs DSL": coefs["cat__InternetService_Fiber optic"] - coefs["cat__InternetService_DSL"],
    "Payment: Electronic check vs Credit card (automatic)": coefs["cat__PaymentMethod_Electronic check"] - coefs["cat__PaymentMethod_Credit card (automatic)"],
    "TechSupport: No vs Yes": coefs["cat__TechSupport_No"] - coefs["cat__TechSupport_Yes"],
}
display(pd.DataFrame({"log-odds contrast": contrasts, "odds ratio": {k: np.exp(v) for k, v in contrasts.items()}}).round(3))
print("Numeric coefficients (per SD):", coefs[[f"num__{c}" for c in NUMERIC_FEATURES]].round(3).to_dict())
""")
obs("p4")
md("""
**Problems & resolutions.** (1) **Grid-edge optima.** The full best-parameter table shows that the
random forest chose `max_depth=None` with `min_samples_leaf=20`. The *largest* leaf size in the grid
won, so the forest prefers more regularisation than the grid offered, and its true optimum may
lie beyond the grid (e.g. leaves of 50). Gradient boosting chose the smallest learning rate (0.03),
also an edge. Neither model differs significantly from LR in the paired test, so we do not widen
the grids after seeing the results (that would be post-hoc tuning). A wider grid is a listed
action for the next CRISP-DM iteration. (2) Grids were kept small and declared before fitting, to limit "tuning to the
noise". (3) Class imbalance: `class_weight` is a tuned option and the threshold is optimised
separately, so the operating point is not stuck at 0.5. (4) **Selection metric vs business
metric.** The declared selection metric (PR-AUC) measures ranking. The Phase 1 business criterion is
profit, which also depends on the threshold. They are not the same: on the test set the
random forest has the highest profit point estimate (Phase 5). We kept the declared rule. Phase 5
reports profit differences with confidence intervals, so the choice can be judged.

**Completion criteria.** ✔ Four techniques trained under the same 5-fold CV design. ✔
Full hyperparameters reported. ✔ Selection rule applied as declared, with paired fold-wise
evidence. ✔ Threshold chosen without the test set. ✔ Coefficients interpreted as contrasts.

**Limitations.** The grids are small. The paired test uses each model's *selected* configuration, chosen on the
same folds (best of 8 / 18 / 12), which is slightly optimistic for the larger grids. With 5 folds the paired test has little power, so "no
significant difference" is not "equal". Nested CV would give a less optimistic estimate of
tuned-model performance; the held-out test set in Phase 5 serves that purpose.
""")

# --------------------------------------------------------------------------- phase 5
md("""
---
## Phase 5: Evaluation

**Purpose.** Judge whether the models meet the *business* objectives, not only the
technical ones, review the process and decide the next steps.

**Subtasks.** 5.1 Evaluate results against the business success criteria (5.1a held-out
metrics · 5.1b uncertainty · 5.1c calibration · 5.1d business value and sensitivity · 5.1e drivers ·
5.1f segments and targeting profile · 5.1g allocation check across groups · 5.1h success-criteria
verdict) · 5.2 Review process · 5.3 Determine next steps (with recommendations).

**Use of the test set.** All modeling decisions (model, hyperparameters, threshold) were fixed in
Phase 4. The test set (1,409 customers) is used here for evaluation and description only
(metrics, bootstrap, importance, profiles). **No modeling decision is made on it.**

### 5.1a Held-out metrics
""")
code("""
test_rows, test_proba = [], {}
for name, gs in searches.items():
    p = gs.best_estimator_.predict_proba(X_test)[:, 1]
    test_proba[name] = p
    for label, t in [("0.50", 0.5), ("chosen", thresholds[name])]:
        m = classification_metrics(y_test, p, t)
        m.update(model=name, threshold_rule=label, profit=expected_profit(y_test, p, t, **BUSINESS))
        test_rows.append(m)
test_table = pd.DataFrame(test_rows).set_index(["model", "threshold_rule"])
display(test_table[["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                    "tp", "fp", "fn", "tn", "profit"]].round(4))
""")
code("""
from sklearn.metrics import roc_curve, precision_recall_curve
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, p in test_proba.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    prec, rec, _ = precision_recall_curve(y_test, p)
    m = classification_metrics(y_test, p)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={m['roc_auc']:.3f})")
    axes[1].plot(rec, prec, label=f"{name} (AP={m['pr_auc']:.3f})")
axes[0].plot([0, 1], [0, 1], "k:", lw=1); axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
axes[1].axhline(y_test.mean(), color="k", ls=":", lw=1); axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
for ax in axes: ax.legend(fontsize=8)
savefig("p5_roc_pr_curves")
""")
md("### 5.1b Uncertainty: bootstrap 95% confidence intervals (1,000 resamples of the test set)")
code("""
from sklearn.metrics import roc_auc_score, average_precision_score
rng = np.random.default_rng(RANDOM_STATE)
yt = y_test.to_numpy(); B = 1000
idx = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]
real = ["Logistic regression", "Random forest", "Gradient boosting"]
boot = {}
for name in real:
    p, t = test_proba[name], thresholds[name]
    rows_b = []
    for i in idx:
        m = classification_metrics(yt[i], p[i], t)
        rows_b.append([m["roc_auc"], m["pr_auc"], m["precision"], m["recall"], m["f1"],
                       expected_profit(yt[i], p[i], t, **BUSINESS)])
    boot[name] = np.array(rows_b)
cols = ["ROC-AUC", "PR-AUC", "precision", "recall", "F1", "profit ($)"]
ci_tab = pd.DataFrame({name: [f"{np.percentile(b[:, j], 2.5):.3f} - {np.percentile(b[:, j], 97.5):.3f}" if j < 5
                              else f"{np.percentile(b[:, j], 2.5):,.0f} - {np.percentile(b[:, j], 97.5):,.0f}"
                              for j in range(6)] for name, b in boot.items()}, index=cols).T
display(ci_tab)
diff_rows = []
for name in ["Random forest", "Gradient boosting"]:
    d = boot[name] - boot["Logistic regression"]
    diff_rows.append({"comparison": f"{name} - LR", **{f"d{c} 95% CI": f"[{np.percentile(d[:, j], 2.5):+.3f}, {np.percentile(d[:, j], 97.5):+.3f}]"
                       if j < 5 else f"[{np.percentile(d[:, j], 2.5):+,.0f}, {np.percentile(d[:, j], 97.5):+,.0f}]"
                       for j, c in enumerate(cols) if c in ("ROC-AUC", "PR-AUC", "recall", "profit ($)")}})
display(pd.DataFrame(diff_rows).set_index("comparison"))
""")
md("### 5.1c Calibration")
code("""
from sklearn.metrics import ConfusionMatrixDisplay, brier_score_loss
from sklearn.calibration import calibration_curve
calib = pd.DataFrame({name: {"Brier score": brier_score_loss(yt, test_proba[name]),
                             "ECE (10 equal-width bins)": expected_calibration_error(yt, test_proba[name]),
                             "mean predicted": test_proba[name].mean(), "observed rate": yt.mean()}
                      for name in ["Dummy (prior)"] + real}).T
display(calib.round(4))
p_sel = test_proba[selected_name]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
ConfusionMatrixDisplay.from_predictions(y_test, (p_sel >= THRESHOLD).astype(int), ax=axes[0],
    display_labels=["Stay", "Churn"], cmap="Blues", colorbar=False)
axes[0].grid(False); axes[0].set_title(f"{selected_name}\\nconfusion matrix @ threshold {THRESHOLD:.2f}")
for name in real:
    frac, mean_pred = calibration_curve(y_test, test_proba[name], n_bins=10, strategy="quantile")
    axes[1].plot(mean_pred, frac, "o-", label=name)
axes[1].plot([0, 1], [0, 1], "k:"); axes[1].set(xlabel="mean predicted probability", ylabel="observed churn rate", title="Calibration (test, deciles)"); axes[1].legend(fontsize=8)
order = np.argsort(-p_sel); cum = np.cumsum(yt[order]) / yt.sum()
pct = np.arange(1, len(yt) + 1) / len(yt)
axes[2].plot(pct, cum, label=selected_name); axes[2].plot([0, 1], [0, 1], "k:", label="random")
axes[2].set(xlabel="share of customers contacted (ranked by risk)", ylabel="share of churners reached", title="Cumulative gains (test)")
axes[2].legend()
savefig("p5_confusion_calibration_gains")
frac, mean_pred = calibration_curve(y_test, p_sel, n_bins=10, strategy="quantile")
display(pd.DataFrame({"mean predicted": mean_pred, "observed": frac, "gap": frac - mean_pred}).round(3).T)
top_decile = order[: int(0.1 * len(yt))]
print(f"Top-10% risk group: churn rate {yt[top_decile].mean():.3f} vs overall {yt.mean():.3f} "
      f"-> lift {yt[top_decile].mean()/yt.mean():.2f}x; reaches {yt[top_decile].sum()/yt.sum():.1%} of churners")
""")
md("### 5.1d Business value: campaign policies and sensitivity to the assumptions")
code("""
def policy_profits(p, t, econ):
    n, k = len(yt), int(np.sum(p >= t))
    rand = np.mean([expected_profit(yt, np.isin(np.arange(n), rng.choice(n, k, replace=False)).astype(float), 0.5, **econ)
                    for _ in range(200)])
    return {"model @ chosen threshold": expected_profit(yt, p, t, **econ), "customers contacted": k,
            "contact everyone": expected_profit(yt, np.ones(n), 0.5, **econ),
            "contact no one": 0.0, "random, same volume (mean of 200 draws)": float(rand)}

display(pd.Series(policy_profits(p_sel, THRESHOLD, BUSINESS), name="test set").round(0).to_frame())
sens = []
for cost in [25, 50, 100]:
    for sr in [0.15, 0.30, 0.50]:
        econ = {"contact_cost": cost, "success_rate": sr, "value_saved": 500.0}
        oof_profit = [expected_profit(y_train, oof, t, **econ) for t in grid_t]
        t_star = float(grid_t[int(np.argmax(oof_profit))])          # re-tuned on TRAIN OOF
        pr = policy_profits(p_sel, t_star, econ)
        sens.append({"contact_cost": cost, "success_rate": sr, "threshold": t_star,
                     "contacted": pr["customers contacted"], "model": pr["model @ chosen threshold"],
                     "everyone": pr["contact everyone"], "random_same_volume": pr["random, same volume (mean of 200 draws)"]})
sens = pd.DataFrame(sens)
sens["outcome"] = np.where(sens.contacted == 0, "contacts nobody (= no-campaign policy)",
                  np.where(sens.model >= sens[["everyone", "random_same_volume"]].max(axis=1).clip(lower=0), "model best", "model NOT best"))
display(sens.round(2))
print("Max test score:", round(p_sel.max(), 3))
""")
md("### 5.1e Drivers: which inputs does the selected model rely on?")
code("""
from sklearn.inspection import permutation_importance
pi = permutation_importance(selected_pipe, X_test, y_test, scoring="average_precision",
                            n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std}, index=FEATURES).sort_values("mean")
imp["mean > 2 SD (shuffle noise)"] = imp["mean"] > 2 * imp["sd"]   # SD over permutation repeats only, NOT test-sample uncertainty
plt.figure(figsize=(8, 6))
plt.barh(imp.index, imp["mean"], xerr=imp["sd"], color="#55A868")
plt.xlabel("drop in PR-AUC when feature is shuffled"); plt.title(f"Permutation importance: {selected_name} (test set)")
savefig("p5_permutation_importance")
display(imp.sort_values("mean", ascending=False).round(4))

# Grouped permutation: correlated features are permuted TOGETHER (same row shuffle), which avoids
# breaking the compensating relation between e.g. tenure and TotalCharges.
# Groups follow the correlation structure: every feature in exactly one group (asserted).
groups = {"tenure & charges (tenure, Monthly/TotalCharges, avg spend)": ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend"],
          "Contract": ["Contract"],
          "services (phone, internet, add-ons, num_services)": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
              "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "num_services"],
          "PaymentMethod": ["PaymentMethod"], "PaperlessBilling": ["PaperlessBilling"],
          "demographics (gender, senior, partner, dependents)": ["gender", "SeniorCitizen", "Partner", "Dependents"]}
assert sorted(sum(groups.values(), [])) == sorted(FEATURES), "groups must cover every feature exactly once"
base_ap = average_precision_score(yt, p_sel); g_rows = []
for gname, cols_g in groups.items():
    drops = []
    for r in range(20):
        Xp = X_test.copy(); perm = np.random.default_rng(r).permutation(len(Xp))
        Xp[cols_g] = X_test[cols_g].to_numpy()[perm]
        drops.append(base_ap - average_precision_score(yt, selected_pipe.predict_proba(Xp)[:, 1]))
    g_rows.append({"group": gname, "mean PR-AUC drop": np.mean(drops), "sd": np.std(drops)})
display(pd.DataFrame(g_rows).set_index("group").sort_values("mean PR-AUC drop", ascending=False).round(4))
""")
md("### 5.1f Segments and targeting profile")
code("""
test_view = X_test.copy(); test_view["p_churn"] = p_sel; test_view["churned"] = yt
test_view["targeted"] = test_view.p_churn >= THRESHOLD
profile = pd.DataFrame({
    "targeted": test_view[test_view.targeted].agg({"tenure": "median", "MonthlyCharges": "median", "num_services": "mean"}),
    "not targeted": test_view[~test_view.targeted].agg({"tenure": "median", "MonthlyCharges": "median", "num_services": "mean"})})
display(profile.round(2))
for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]:
    share = pd.crosstab(test_view[col], test_view.targeted, normalize="columns").round(3)
    share.columns = ["share among not targeted", "share among targeted"]
    display(share)

# Segments: each defined INDEPENDENTLY (they overlap; a customer can be in several). Descriptive, all rows.
segments = {
    "New fiber, month-to-month (tenure<=12)": (data.Contract == "Month-to-month") & (data.tenure <= 12) & (data.InternetService == "Fiber optic"),
    "Month-to-month + electronic check": (data.Contract == "Month-to-month") & (data.PaymentMethod == "Electronic check"),
    "Internet without security AND without tech support": (data.InternetService != "No") & (data.TechSupport == "No") & (data.OnlineSecurity == "No"),
    "Two-year contract": data.Contract == "Two year",
    "All customers": pd.Series(True, index=data.index)}
display(pd.DataFrame({k: {"customers": int(m.sum()), "churn_rate": data.loc[m, TARGET].mean()} for k, m in segments.items()}).T.round(3))

# Conditional evidence: does payment method matter WITHIN a contract type (confounding check)?
display(data.pivot_table(index="PaymentMethod", columns="Contract", values=TARGET, aggfunc=["mean", "size"]).round(3))
# ... and protection services within fiber month-to-month customers
fm = data[(data.Contract == "Month-to-month") & (data.InternetService == "Fiber optic")]
display(fm.groupby(["TechSupport", "OnlineSecurity"])[TARGET].agg(churn_rate="mean", customers="size").round(3))
""")
md("### 5.1g Allocation check: who would receive offers?")
code("""
alloc = []
for col in ["gender", "SeniorCitizen"]:
    for lvl, g in test_view.groupby(col):
        alloc.append({"attribute": col, "group": lvl, "customers": len(g), "targeted_rate": g.targeted.mean(),
                      "actual_churn_rate": g.churned.mean(), "recall_in_group": g.loc[g.churned == 1, "targeted"].mean(),
                      "fpr_in_group": g.loc[g.churned == 0, "targeted"].mean(),
                      "precision_in_group": g.loc[g.targeted, "churned"].mean()})
display(pd.DataFrame(alloc).set_index(["attribute", "group"]).round(3))
""")
obs("p5")
md("### 5.1h Success criteria (Phase 1) vs. observed")
code("""
sel = test_table.loc[(selected_name, "chosen")]
rec_ci = np.percentile(boot[selected_name][:, 3], [2.5, 97.5])
lr_rule_ok = selected_name == "Logistic regression" or cv_table.loc[selected_name, "cv_pr_auc"] - lr_mean > lr_sd
criteria = pd.DataFrame([
    ("1a ROC-AUC >= 0.80", f"{sel.roc_auc:.3f} (95% CI {ci_tab.loc[selected_name, 'ROC-AUC']})", sel.roc_auc >= SUCCESS_CRITERIA["min_roc_auc"]),
    ("1b PR-AUC >= 2 x prevalence", f"{sel.pr_auc:.3f} vs {2*yt.mean():.3f}", sel.pr_auc >= SUCCESS_CRITERIA["min_pr_auc_over_prevalence"] * yt.mean()),
    ("2 Beats dummy; LR-or-better rule applied", f"PR-AUC {sel.pr_auc:.3f} vs dummy {test_table.loc[('Dummy (prior)','chosen')].pr_auc:.3f}; rule -> {selected_name}",
     (sel.pr_auc > test_table.loc[("Dummy (prior)", "chosen")].pr_auc) and lr_rule_ok),
    ("3 Recall >= 0.70 at operating threshold", f"{sel.recall:.3f} (95% CI {rec_ci[0]:.3f}-{rec_ci[1]:.3f}): met on point estimate only", sel.recall >= SUCCESS_CRITERIA["min_recall"]),
    ("4 No leakage detectable", "Phase 3 asserted checks; Pipeline-only fitting; OOF threshold; temporal caveat", bool(all(checks.values()))),
    ("Business: beats contact-all / random / none", "see 5.1d", bool(sens.query("contact_cost == 50 and success_rate == 0.30").outcome.iloc[0] == "model best")),
], columns=["criterion", "observed", "met"])
with pd.option_context("display.max_colwidth", None):
    display(criteria)
""")
md("""
### 5.2 Review of process
| Check | Outcome |
|---|---|
| Leakage | `customerID` excluded. No feature is computed from the label. All encoders and scalers are fitted inside CV folds (`Pipeline`). The threshold was tuned on OOF training predictions only. **Open risk:** label-dependent measurement time (Phase 3 caveat). |
| Test set hygiene | No modeling decision was made on the test set. It was used for evaluation, uncertainty and description. |
| Metric choice | PR-AUC and recall are reported next to accuracy, because accuracy is inflated by the 73% majority class (the dummy model reaches about 0.73 accuracy while finding nobody). |
| Statistical uncertainty | Bootstrap CIs on every headline metric and on model differences; paired fold-wise test in Phase 4. |
| Selection vs business metric | The PR-AUC rule chose LR. Profit differences between models are reported with CIs in 5.1b. |
| Missed opportunities | Survival modeling of *time-to-churn*. Uplift modeling (who responds *because* of the offer) once campaign data exists. Time-stamped data. |

### 5.3 Next steps / decision
The model meets the pre-specified technical criteria (recall only on its point estimate). We proceed to
deployment **as a pilot**, under three conditions: (1) a **randomised control group** to measure the
real retention effect and replace the assumed 30% success rate; (2) drift monitoring (Phase 6);
(3) a next iteration that re-tests gradient boosting and random forest with wider grids, on time-stamped data.

### Recommendations, with the strength of evidence for each
| # | Recommendation | Evidence | Evidence type |
|---|---|---|---|
| 1 | Offer month-to-month customers a discounted 12-month contract, prioritised by score | Churn 43% vs 11% / 3%. Contract is the second most important *single* feature and the third group (5.1e). Largest LR contrast (OR 3.4). | Model + EDA |
| 2 | Early-tenure onboarding programme (months 0–12) | Tenure is the strongest single feature, and the tenure & charges group the strongest group. 55% churn in months 0–6 on month-to-month. | Model + EDA |
| 3 | Free trial of OnlineSecurity / TechSupport for at-risk internet customers | Unconditional segment churn and the within-fiber-month-to-month comparison (5.1f) | EDA + conditional; model importance of the service group (5.1e) |
| 4 | Encourage automatic payment | Electronic check churns more even *within* month-to-month (53.7% vs 32–34%, 5.1f), but the model gains little from PaymentMethod once the other features are known (importance not distinguishable from 0) | **Conditional association only: lower priority, test in the pilot** |
| 5 | Investigate fiber value for money (product/network teams, not a customer-level offer) | Fiber 42% churn; the new fiber month-to-month segment churns most | EDA |
| 6 | Contact customers with score ≥ threshold; re-tune the threshold as real costs and response rates become known | 5.1d profit and sensitivity analysis | Model + assumptions |

All recommendations rest on associations. Their causal effect must be confirmed in the randomised pilot.

**Problems & resolutions.** (1) Segment statistics were first computed with mutually exclusive,
priority-ordered segments. This understated the rates of the later segments. They are now defined
independently and reported as overlapping. (2) PaymentMethod looked like a driver from marginal
rates. The conditional table shows the association persists within contract types, but the model-based
evidence is weak, so its recommendation is down-graded to "test in pilot". (3) The first
version claimed good calibration from a plot alone. Brier score, ECE and the per-decile gaps are now reported.

**Completion criteria.** ✔ All models evaluated on held-out data with CIs. ✔ Calibration
quantified. ✔ Business value and sensitivity computed. ✔ Drivers (single and grouped). ✔ Allocation
check. ✔ Success criteria verdict. ✔ Process review. ✔ Decision and next steps.

**Limitations.** One random split of one snapshot. CIs reflect test-sample noise only, not shift over time.
Permutation importance describes the model, not causal effects. The profit numbers inherit the assumed economics.
""")

# --------------------------------------------------------------------------- phase 6
md("""
---
## Phase 6: Deployment

**Purpose.** Put the knowledge and the model to use, and plan how to keep it working.

**Subtasks.** 6.1 Plan deployment · 6.2 Plan monitoring and maintenance · 6.3 Produce
final report · 6.4 Review project.

### 6.1 Deployment plan
* **Artifact.** The selected `Pipeline` (preprocessing + model) is saved with `joblib`, together
  with `model_metadata.json` (threshold, "High" cut-off, features, metrics, library versions).
* **Risk bands.** *Low*: below the operating threshold (no contact). *Medium*: contacted.
  *High*: score ≥ 90th percentile of out-of-fold training scores, i.e. the top risk decile, which has
  the highest precision (lift about 2.8× on test) and receives the most generous offers.
* **Interfaces.** (a) `app/streamlit_app.py`: single-customer scorer with heuristic
  suggestions, plus CSV batch upload with input validation. (b) `app/batch_score.py`: command-line batch scorer.
* **Run locally.** `streamlit run app/streamlit_app.py`. The app is **not** deployed to a public server.
""")
code("""
import joblib
from datetime import date
model_path = MODEL_DIR / "churn_model.joblib"
joblib.dump(selected_pipe, model_path, compress=3)
HIGH_CUTOFF = float(np.round(np.quantile(oof, 0.90), 3))
sel_test = test_table.loc[(selected_name, "chosen")]
metadata = {
    "model_name": selected_name,
    "best_params": {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                    for k, v in cv_table.loc[selected_name, "best_params"].items()},
    "threshold": THRESHOLD, "threshold_rule": "max expected profit on training OOF predictions",
    "high_cutoff": HIGH_CUTOFF, "high_cutoff_rule": "90th percentile of training OOF scores (top risk decile)",
    "business_assumptions": BUSINESS, "features": FEATURES,
    "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
    "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
    "train_churn_rate": float(y_train.mean()),
    "test_metrics": {k: float(sel_test[k]) for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]},
    "test_recall_95ci": [float(x) for x in rec_ci],
    "cv_metrics": {k: float(cv_table.loc[selected_name, k]) for k in ["cv_pr_auc", "cv_roc_auc", "cv_f1"]},
    "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__},
    "created": str(date.today()),
}
(MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
test_table.round(4).to_csv(MODEL_DIR / "test_metrics_all_models.csv")
cv_out = cv_table.copy(); cv_out["best_params"] = cv_out["best_params"].astype(str)
cv_out.round(4).to_csv(MODEL_DIR / "cv_metrics_all_models.csv")
# reference distributions for drift monitoring (training data + OOF scores)
ref = X_train[["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService", "PaymentMethod"]].copy()
ref["score"] = oof; ref.to_csv(MODEL_DIR / "monitoring_reference.csv", index=False)
print("Saved:", model_path.name, f"({model_path.stat().st_size/1e3:.0f} kB), model_metadata.json, monitoring_reference.csv")
print("High-risk cut-off (top OOF decile):", HIGH_CUTOFF)

reloaded = joblib.load(model_path)
same = np.allclose(reloaded.predict_proba(X_test)[:, 1], p_sel)
print("Reloaded model reproduces test predictions:", same); assert same
raw_sample = raw.loc[X_test.index[:5]].drop(columns=[TARGET])
served = reloaded.predict_proba(prepare(raw_sample)[FEATURES])[:, 1]
assert np.allclose(served, p_sel[:5]); print("Raw-row serving path matches:", np.round(served, 3))
""")
code("""
# Batch scoring of the full customer file with the same logic as app/batch_score.py
all_scores = reloaded.predict_proba(prepare(raw.drop(columns=[TARGET]))[FEATURES])[:, 1]
scored = pd.DataFrame({ID_COL: raw[ID_COL], "churn_probability": all_scores.round(4),
                       "risk_band": [risk_band(p, THRESHOLD, HIGH_CUTOFF) for p in all_scores],
                       "contact": all_scores >= THRESHOLD}).sort_values("churn_probability", ascending=False)
print(f"Scored {len(scored)} customers; recommended for contact: {int(scored.contact.sum())}")
display(scored.head(8))
display(scored.risk_band.value_counts().to_frame("customers"))
""")
md("""
#### Results and observations (Phase 6, artifacts)
* The 2 kB pipeline reloads and reproduces the test predictions exactly. Scoring raw CSV rows through `prepare()` gives
  identical scores, so serving and training logic match.
* Scoring the full customer file flags 2,452 of 7,043 customers (34.8%) for contact. 707 of them (10.0%, by construction
  of the top-decile cut-off) are High priority.

### 6.2 Monitoring and maintenance plan
| What | How | Trigger |
|---|---|---|
| Input drift (numeric) | `psi()` for tenure, MonthlyCharges, TotalCharges vs `models/monitoring_reference.csv` | PSI > 0.1 investigate; > 0.25 retrain |
| Input drift (categorical) | `psi()` **and** `max_share_shift()` for Contract, InternetService, PaymentMethod | PSI > 0.1 **or** any level's share moves by > 10 points → investigate. PSI alone is too lax for a few-level variable (see demo) |
| Score drift | PSI of predicted scores; share above threshold | PSI > 0.25, or share targeted changes > 50% relative |
| Performance | Once churn outcomes for a scored month are known: PR-AUC, recall at threshold | PR-AUC more than 0.05 below the Phase 5 value |
| Business value | Retention in treated vs randomised control group | Uplift not significantly > 0 after the pilot → revisit the strategy |
| Retraining | Quarterly, or on a trigger; re-run the notebook; tests must pass before replacing the artifact | — |

Demonstration on train vs test (same snapshot, so PSI should be near 0), then on a simulated shifted batch:
""")
code("""
mon = {c: psi(ref[c], X_test[c]) for c in ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService", "PaymentMethod"]}
mon["predicted score"] = psi(oof, p_sel)
display(pd.Series(mon, name="PSI train vs test").round(4).to_frame())
# Sanity check that PSI reacts to real shift: simulate a batch where month-to-month share rises sharply
shifted = X_test["Contract"].where(np.random.default_rng(0).random(len(X_test)) > 0.5, "Month-to-month")
ps, sh = psi(ref["Contract"], shifted), max_share_shift(ref["Contract"], shifted)
print(f"Simulated batch: month-to-month share {(ref['Contract'] == 'Month-to-month').mean():.1%} -> {(shifted == 'Month-to-month').mean():.1%}")
print(f"PSI(Contract) = {ps:.3f} (> 0.1 investigate: {ps > 0.1}; > 0.25: {ps > 0.25}) | max share shift = {sh:.3f} (> 0.10: {sh > 0.10})")
print("Train vs test max share shift:", {c: round(max_share_shift(ref[c], X_test[c]), 4) for c in ["Contract", "InternetService", "PaymentMethod"]})
""")
md("""
### 6.3 Final report
`reports/methodology_report.md` (academic report), `reports/medium_article.md` (non-technical draft) and
`critique_log.md` (review record).

### 6.4 Project review (experience documentation)
| What went well | What went wrong or was hard | What to do differently |
|---|---|---|
| Declaring the success criteria, the selection rule and the threshold method *before* modeling kept the evaluation honest | A first-draft justification of `num_services` ("fewer services, more churn") was contradicted by the data (non-monotonic) and corrected | Check every narrative claim against a computed number before writing it |
| A single shared module (`src/`) gives identical logic in notebook, app and tests | Priority-ordered segments understated segment churn; found in review and fixed | Define segments independently and state their overlap |
| Simple LR was competitive and easy to explain | Without timestamps, leakage through exit-time measurements cannot be excluded | Request time-stamped extracts at project start (Phase 1 data requirements) |
| Bootstrap and paired tests stopped over-claiming model differences | Campaign economics had to be assumed | Get finance input and pilot data in the next cycle |

**Problems & resolutions.** (1) The batch upload validation in the first app version ran after
`prepare()`, so a malformed CSV crashed the app. Validation now checks raw columns first and is
unit-tested. (2) The monitoring function lived only in the notebook. It is now in `src/` with
categorical support and tests. (3) The arbitrary 0.6 "High" cut-off was replaced by the top-decile rule. (4) Review
cycle 2 showed that the batch path still crashed on 0-byte or binary files and silently scored invalid values (unknown levels,
negative tenure). Parsing and `validate_input()` now reject such files with a clear message; tested for each case. (5) The
demo showed that a 22-point jump in month-to-month share gives PSI = 0.22, below the textbook 0.25 alarm. Categorical
monitoring now uses PSI > 0.1 plus a per-level share-shift rule.

**Completion criteria.** ✔ Model and metadata saved. ✔ Reload reproduces predictions exactly. ✔ Raw-row
serving path verified. ✔ Full-file batch scoring run. ✔ Streamlit app and batch CLI provided and tested
(`tests/`). ✔ Monitoring plan with working, tested PSI and saved reference data.

**Limitations.** Local deployment only, with no authentication or CRM integration. The pickled model depends on
the scikit-learn version recorded in the metadata. Action suggestions are heuristic rules, not
per-customer explanations.
""")


# --------------------------------------------------------------------------- end
md("""
---
## Findings
""")
obs("findings")
md("""
## Limitations
* **Synthetic or sample data.** The IBM Telco data is a teaching dataset. The patterns are
  plausible, but they are not evidence about a real operator.
* **No time dimension.** We cannot validate out-of-time or model *when* churn happens.
  A random split may overestimate performance on future cohorts. Exit-time measurement of
  tenure and charges for churners is a leakage risk that cannot be excluded (Phase 3).
* **Assumed economics.** Profit numbers depend on the stated assumptions. The
  sensitivity analysis shows how the decision changes with them.
* **Correlation, not causation.** Drivers explain predictions, not the effect of
  interventions. The randomised pilot is required.
* **Fairness.** `gender` and `SeniorCitizen` are inputs. Gender's permutation importance is
  about 0, and targeting rates for women and men are almost equal (35.7% vs 35.2%, 5.1g). Senior citizens
  are targeted about twice as often (62.6% vs 30.3%), in line with their higher observed churn
  (44% vs 23%). This is defensible for *offers*, but it should be reviewed by the business before production.

## Conclusion
""")
obs("conclusion")
md("""
## References
1. Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.
2. Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining. *Proc. 4th Int. Conf. on the Practical Applications of Knowledge Discovery and Data Mining*, 29–39.
3. IBM. *Telco Customer Churn* sample dataset. https://github.com/IBM/telco-customer-churn-on-icp4d ; Kaggle mirror: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
5. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3).
6. Verbeke, W., Martens, D., Mues, C., & Baesens, B. (2011). Building comprehensible customer churn prediction models with advanced rule induction techniques. *Expert Systems with Applications*, 38(3), 2354–2364.
7. Efron, B., & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
8. Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML* (expected calibration error).
10. Siddiqi, N. (2006). *Credit Risk Scorecards* (Population Stability Index). Wiley.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = HERE / "01_CRISP_DM_Telco_Churn.ipynb"
nbf.write(nb, out)
print("Wrote", out, "with", len(cells), "cells")
