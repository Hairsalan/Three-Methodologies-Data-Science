"""Builds 02_SEMMA_Adult_Income.ipynb. Embeds src/adult_income.py verbatim (Colab self-contained).
Run from the project folder:  python notebooks/build_notebook.py
"""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

HERE = Path(__file__).resolve().parent
SRC = (HERE.parent / "src" / "adult_income.py").read_text(encoding="utf-8")
OBS = {}
obs_file = HERE / "observations.md"
if obs_file.exists():
    key = None
    for line in obs_file.read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith("@@"):
            key = line[2:].strip(); OBS[key] = ""
        elif key:
            OBS[key] += line
cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(dedent(t).strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(dedent(t).strip()))


def obs(key, title="Results and observations"):
    text = OBS.get(key, "").strip()
    md(f"#### {title}\n\n" + (text or "_Pending: written after the first full execution._"))


md("""
# Predicting Income Level with SEMMA
### Adult Census Income: Sample → Explore → Modify → Model → Assess

**Research question.** *Can we predict whether an individual earns more than $50,000 annually
using census-related features?* And, given that such predictions could affect people, *how
does the model perform for different demographic groups?*

**Dataset.** Adult Census Income (UCI Machine Learning Repository, extracted by Barry Becker from
the 1994 US Census database; Kaggle mirror `uciml/adult-census-income`). It has 32,561 records,
14 attributes and a binary income label (≤50K / >50K). The Kaggle `adult.csv` and the UCI
`adult.data` file contain the same records. The notebook accepts either.

**Methodology.** SEMMA was defined by SAS Institute for SAS Enterprise Miner. It has five phases:

| Phase | Core question in this project |
|---|---|
| **Sample** | Which records, how partitioned, and are the partitions representative? |
| **Explore** | What do the training data look like: distributions, missingness, relationships, anomalies? |
| **Modify** | Which transformations, groupings and feature selections follow from exploration? |
| **Model** | Which algorithms, tuned how, on which partition? |
| **Assess** | How good, how reliable, and *for whom*? Which model goes forward? |

SEMMA, unlike CRISP-DM, has **no business-understanding or deployment phase**. It starts from data.
We add a short problem framing below and a scoring interface at the end. These are clearly marked
as outside SEMMA's five phases.

Each phase documents: purpose · subtasks · what was done and why · code and evidence · results ·
figures · problems and resolutions · completion criteria · limitations.

**Problem framing (outside SEMMA).** Possible uses are market segmentation or eligibility screening for
outreach programmes. Because income prediction can disadvantage groups if misused (credit,
hiring, pricing), a subgroup performance and bias assessment is a *required* part of Assess, not an
optional extra. Success criteria fixed in advance: validation and test **ROC-AUC ≥ 0.85**,
a clear improvement over the majority-class baseline on PR-AUC and F1, and a documented subgroup
assessment covering sex, race and age.
""")

md("""
## 0. Setup and data acquisition
`DATA_SOURCE`: `"auto"` uses a local file if present, otherwise the Kaggle API (if a token is configured),
otherwise the UCI repository. `"kaggle"` (Colab) uploads your `kaggle.json`; it is never committed.
`"upload"` (Colab) lets you upload `adult.csv` from Kaggle manually.
""")
code("""
import sys, os, json, shutil, subprocess, warnings, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

warnings.filterwarnings("ignore", category=FutureWarning)
IN_COLAB = "google.colab" in sys.modules
PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR, FIG_DIR, MODEL_DIR = (PROJECT_DIR / d for d in ("data", "figures", "models"))
for d in (DATA_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight"); plt.show()

print("Python", platform.python_version(), "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__)
""")
md("### Project code module (exact copy of `src/adult_income.py`)")
code(SRC)
code("""
DATA_SOURCE = "auto"   # "auto" | "kaggle" | "upload"
if IN_COLAB and DATA_SOURCE == "kaggle":
    from google.colab import files
    files.upload()                                   # select kaggle.json
    kdir = Path.home() / ".kaggle"; kdir.mkdir(exist_ok=True)
    shutil.move("kaggle.json", kdir / "kaggle.json"); os.chmod(kdir / "kaggle.json", 0o600)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
elif IN_COLAB and DATA_SOURCE == "upload":
    from google.colab import files
    up = files.upload()                              # select adult.csv
    (DATA_DIR / DATA_FILE).write_bytes(up[next(iter(up))])

path = get_data(DATA_DIR)
raw = load_raw(path)
print("Loaded", path.name, "->", raw.shape)
display(raw.head())
""")

# ------------------------------------------------------------------ SAMPLE
md("""
---
## Phase 1: Sample

**Purpose.** Decide *which* data the analysis uses and split it into partitions with separate
roles. Learning (train), tuning and model selection (validation) and the final unbiased check (test)
must use different records, and every partition must represent the population.

**Subtasks.** 1.1 Define the population and sampling unit · 1.2 Gate data quality that affects
sampling (exact duplicates) · 1.3 Choose the sampling strategy (full data vs subsample;
simple random vs stratified; oversampling?) · 1.4 Partition into train / validation / test · 1.5
Verify representativeness of every partition.

**Decisions.**
* **Population / unit:** one row = one person in the 1994 Census extract (32,561 rows). The
  extract was itself drawn by the dataset creators with filters (age > 16, hours > 0, etc.), so our
  population is *that extract*, not the US population.
* **Full data, not a subsample, for modeling.** 32k rows train in seconds, so subsampling would only
  add variance. Subsampling is still *demonstrated* in 1.3: SEMMA's rationale for sampling is
  efficiency on large data, and the simulation shows how strategy affects estimates.
* **Exact duplicates are removed before partitioning.** Otherwise the same record could land in
  both train and test, which is a subtle leak.
* **Stratified 60/20/20 split on income × sex.** Stratifying on the target keeps class balance.
  Adding sex keeps the subgroups needed for the fairness assessment the same size in every partition.
* **No oversampling.** 24% positives is moderate imbalance. We handle it with metric choice (PR-AUC,
  F1) and threshold selection instead of synthetic records.
""")
code("""
data_all = encode_target(raw)
n_before = len(data_all)
dup_mask = data_all.duplicated()
print(f"Exact duplicate rows: {dup_mask.sum()} of {n_before}")
display(data_all[data_all.duplicated(keep=False)].sort_values(list(data_all.columns)).head(6))
data_all = data_all.drop_duplicates().reset_index(drop=True)
print("Rows after de-duplication:", len(data_all), "| positive rate:", round(data_all[TARGET].mean(), 4))
""")
md("""
### 1.3 Sampling strategy demonstration: simple random vs stratified samples
We draw 500 samples of 1,000 records each, using two strategies, and compare how much the
estimated >50K rate and the estimated share of women vary between samples. A design with lower
variance gives more reliable estimates from the same sample size.
""")
code("""
rng = np.random.default_rng(RANDOM_STATE)
strata = data_all[TARGET].astype(str) + "_" + data_all["sex"]
sim = []
for rep in range(500):
    srs = data_all.sample(1000, random_state=rng.integers(1e9))
    strat = pd.concat([g.sample(int(round(1000 * len(g) / len(data_all))), random_state=int(rng.integers(1e9)))
                       for _, g in data_all.groupby(strata)])   # proportional allocation per stratum
    for name, s in [("simple random", srs), ("stratified (income x sex)", strat)]:
        sim.append({"design": name, "pos_rate": s[TARGET].mean(), "female_share": (s.sex == "Female").mean(),
                    "mean_age": s.age.mean(), "married_share": (s.marital_status == "Married-civ-spouse").mean()})
sim = pd.DataFrame(sim)
summary = sim.groupby("design").agg(["mean", "std"]).round(4)
display(summary)
for col in ["mean_age", "married_share"]:
    r = sim.groupby("design")[col].std()
    print(f"{col}: SD ratio stratified/SRS = {r.iloc[1] / r.iloc[0]:.2f}  (variable NOT used for stratification)")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, col, truth in [(axes[0], "pos_rate", data_all[TARGET].mean()), (axes[1], "female_share", (data_all.sex == "Female").mean())]:
    sns.histplot(data=sim, x=col, hue="design", bins=30, ax=ax, element="step")
    ax.axvline(truth, color="k", ls="--"); ax.set_title(f"{col}: 500 samples of n=1000 (dashed = population)")
savefig("s1_sampling_design_variance")
""")
md("### 1.4 Partitioning: train 60% / validation 20% / test 20%")
code("""
from sklearn.model_selection import train_test_split
strat_key = data_all[TARGET].astype(str) + "_" + data_all["sex"]
train_df, temp_df = train_test_split(data_all, test_size=0.40, stratify=strat_key, random_state=RANDOM_STATE)
valid_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=strat_key.loc[temp_df.index], random_state=RANDOM_STATE)
parts = {"population": data_all, "train": train_df, "validation": valid_df, "test": test_df}

rep = pd.DataFrame({k: {"rows": len(v), "share": len(v) / len(data_all), ">50K rate": v[TARGET].mean(),
                        "female share": (v.sex == "Female").mean(), "non-White share": (v.race != "White").mean(),
                        "mean age": v.age.mean(), "mean hours": v.hours_per_week.mean(),
                        "missing occupation": v.occupation.isna().mean()} for k, v in parts.items()}).T
display(rep.round(4))
assert len(set(train_df.index) & set(valid_df.index)) == 0 and len(set(train_df.index) & set(test_df.index)) == 0 \\
       and len(set(valid_df.index) & set(test_df.index)) == 0
print("Partitions are disjoint and cover", len(train_df) + len(valid_df) + len(test_df), "rows")
""")
code("""
# 1.5 Representativeness tests: chi-square for categorical, KS for numeric (each partition vs the rest)
from scipy.stats import chi2_contingency, ks_2samp
tests = []
labels = pd.Series("train", index=data_all.index); labels[valid_df.index] = "validation"; labels[test_df.index] = "test"
for col in ["race", "marital_status", "workclass", "education", "relationship"]:
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(data_all[col].fillna("NA"), labels))
    tests.append({"variable": col, "test": "chi-square (3 partitions)", "p_value": p})
for col in ["age", "hours_per_week", "education_num", "capital_gain"]:
    p = ks_2samp(train_df[col], pd.concat([valid_df, test_df])[col]).pvalue
    tests.append({"variable": col, "test": "KS train vs rest", "p_value": p})
tests = pd.DataFrame(tests); tests["reject_at_0.05"] = tests.p_value < 0.05
# Note: KS assumes continuous data; for heavily tied/discrete variables (capital_gain is 92% zeros)
# the KS p-value is conservative, so standardized mean differences are shown as well.
smd = {c: (train_df[c].mean() - pd.concat([valid_df, test_df])[c].mean()) / data_all[c].std()
       for c in ["age", "hours_per_week", "education_num", "capital_gain"]}
print("Standardized mean differences train vs rest (|SMD| < 0.1 = negligible):", {k: round(v, 4) for k, v in smd.items()})
display(tests.round(4))
""")
obs("sample")
md("""
**Reading the simulation.** On the two stratification variables (income, sex), proportional allocation
fixes the composition of every sample, so their sampling variance is zero *by construction*.
The informative comparison is on variables *not* used for stratification (age, marital status):
stratifying on correlated variables reduces their variance only modestly (ratios printed above).

**Problems & resolutions.** (1) The Kaggle and UCI copies have different formats (header row,
dotted names, leading spaces). `load_raw` normalises both to one schema. (2) Duplicates
could leak across partitions, so they are removed *before* splitting. (3) A stratification key with
very small cells (e.g. race × sex × income) would make some strata too small, so we stratify on
income × sex and *check* race afterwards.

**Completion criteria.** ✔ Population and unit defined. ✔ Duplicates handled. ✔ Sampling design
justified and demonstrated by simulation. ✔ Disjoint stratified partitions. ✔ Representativeness
checked: all standardized mean differences are negligible (|SMD| < 0.1, the primary evidence). The χ²/KS tests do not reject,
which is expected for a random split and is *not* proof of equivalence.

**Limitations.** The extract is a non-random, 1994-era subset of the Census. Representativeness
of the partitions with respect to *this extract* does not imply representativeness of today's population.
""")

# ------------------------------------------------------------------ EXPLORE
md("""
---
## Phase 2: Explore

**Purpose.** Understand the *training* partition: distributions, data quality, relationships with
the target and anomalies. These findings drive the Modify phase. Validation and test partitions are
**not** explored, so no information leaks from them into design decisions.

**Subtasks.** 2.1 Univariate profiles · 2.2 Missing-value and anomaly analysis · 2.3 Redundancy
checks · 2.4 Bivariate relationships with the target · 2.5 Variable importance screening ·
2.6 Sensitive attributes and proxies.
""")
code("""
eda = train_df.copy()
print("Training partition:", eda.shape)
display(eda.describe().T.round(2))
display(eda.describe(include="object").T)
""")
code("""
num = ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss", "fnlwgt"]
fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
for ax, col in zip(axes.ravel(), num):
    sns.histplot(data=eda, x=col, hue=TARGET, bins=40, stat="density", common_norm=False, element="step", ax=ax)
    ax.set_title(f"{col} by income (density)")
savefig("s2_numeric_distributions")
skew = eda[num].skew().round(2); zeros = (eda[num] == 0).mean().round(3)
display(pd.DataFrame({"skewness": skew, "share_zero": zeros}))
""")
code("""
# 2.2 Missingness and anomalies
miss = eda.isna().mean().loc[lambda s: s > 0].round(4)
print("Share missing ('?') per column:"); display(miss.to_frame("share"))
both = (eda.workclass.isna() & eda.occupation.isna()).sum()
print(f"workclass missing: {eda.workclass.isna().sum()} | occupation missing: {eda.occupation.isna().sum()} | both: {both}")
print("Occupation missing while workclass known:", eda.loc[eda.occupation.isna() & eda.workclass.notna(), "workclass"].value_counts().to_dict())
print(">50K rate when occupation missing: %.3f vs known: %.3f" % (eda.loc[eda.occupation.isna(), TARGET].mean(), eda.loc[eda.occupation.notna(), TARGET].mean()))
print("capital_gain == 99999 (top-coded):", (eda.capital_gain == 99999).sum(), "rows; >50K rate among them:", eda.loc[eda.capital_gain == 99999, TARGET].mean())
print("hours_per_week == 99:", (eda.hours_per_week == 99).sum(), "| age max:", eda.age.max())
""")
code("""
# 2.3 Redundancy: is education exactly determined by education_num?
ct = pd.crosstab(eda.education, eda.education_num)
print("Distinct education_num values per education level:", ct.gt(0).sum(axis=1).max(),
      "| distinct education levels per education_num:", ct.gt(0).sum(axis=0).max())
# relationship vs marital status / sex
display(pd.crosstab(eda.relationship, eda.sex))
""")
code("""
cats = ["workclass", "education", "marital_status", "occupation", "relationship", "race", "sex"]
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for ax, col in zip(axes.ravel(), cats + ["native_country"]):
    s = eda[col].fillna("Missing")
    if col == "native_country":
        s = s.where(s.isin(s.value_counts().head(8).index), "Other")
    r = eda.groupby(s)[TARGET].agg(["mean", "size"]).sort_values("mean")
    ax.barh(r.index, r["mean"], color="#4C72B0"); ax.axvline(eda[TARGET].mean(), color="k", ls="--", lw=1)
    for i, (m, n) in enumerate(zip(r["mean"], r["size"])):
        ax.text(m + 0.01, i, f"{m:.0%} (n={n})", va="center", fontsize=7)
    ax.set_xlim(0, 0.85); ax.set_title(f">50K rate by {col}")
savefig("s2_income_rate_by_category")
""")
code("""
# 2.5 Importance screening: mutual information with the target (training data only)
from sklearn.feature_selection import mutual_info_classif
screen = eda.drop(columns=[TARGET]).copy()
disc = []
for c in screen.columns:
    if screen[c].dtype == object:
        screen[c] = screen[c].fillna("Missing").astype("category").cat.codes; disc.append(True)
    else:
        disc.append(False)
mi = pd.Series(mutual_info_classif(screen, eda[TARGET], discrete_features=disc, random_state=RANDOM_STATE),
               index=screen.columns).sort_values()
plt.figure(figsize=(7, 4.5)); mi.plot.barh(color="#55A868"); plt.title("Mutual information with >50K (training partition)")
savefig("s2_mutual_information")
display(mi.sort_values(ascending=False).round(4).to_frame("mutual_information"))
""")
code("""
# 2.6 Sensitive attributes: base rates and intersection
display(eda.groupby("sex")[TARGET].agg(n="size", rate="mean").round(3))
display(eda.groupby("race")[TARGET].agg(n="size", rate="mean").round(3))
plt.figure(figsize=(8, 3.5))
sns.heatmap(eda.pivot_table(index="sex", columns="race", values=TARGET, aggfunc="mean"), annot=True, fmt=".0%", cmap="Blues")
plt.title(">50K rate by sex x race (training partition)")
savefig("s2_sex_race_base_rates")
""")
obs("explore")
md("""
**Problems & resolutions.** (1) Missing values are coded as `"?"`, not as blanks. `load_raw` converts them to NaN,
otherwise they would appear as a valid category and be invisible to missingness checks. (2) `workclass` and
`occupation` are missing together (the 3 extra missing occupations are all `Never-worked`), so a joint missingness
mechanism (people not in work) is likely. This motivated a shared "Unknown" category instead of imputation.
(3) `capital_gain = 99999` is a top-code (all 95 such rows earn >50K). It is kept because it carries
signal, and transformed in Modify.

**Completion criteria.** ✔ All 14 attributes profiled. ✔ Missingness quantified and its mechanism
investigated. ✔ Anomalies (top-coding) found. ✔ Redundancy tested. ✔ Bivariate relationships and
an importance screen computed. ✔ Sensitive attributes and proxies examined. ✔ Every Modify decision
below cites a finding from this phase.

**Limitations.** Exploration is univariate and bivariate. Higher-order interactions are left to the models.
MI estimates for continuous variables depend on the k-NN estimator's settings.
""")

# ------------------------------------------------------------------ MODIFY
md("""
---
## Phase 3: Modify

**Purpose.** Transform, group, derive and select variables so the data suits the modeling
techniques, based on what Explore found.

**Subtasks.** 3.1 Treat missing values · 3.2 Group rare and high-cardinality levels · 3.3 Transform skewed
variables · 3.4 Select / drop variables · 3.5 Encode and scale · 3.6 Define the sensitive-attribute-free
feature set.

| Explore finding | Modify action | Why |
|---|---|---|
| `?` in workclass/occupation/native_country; missing occupation has a *lower* >50K rate | Explicit `Unknown` category | Missingness carries information. Deleting about 7% of rows or imputing the mode would distort it. |
| `Without-pay`, `Never-worked` have tiny counts | Merge into `No-pay` | Unstable estimates for tiny levels |
| 7 marital levels with 3 clear income regimes | `marital_group`: Married / Previously-married / Never-married | Fewer parameters, same signal |
| native_country: 41 levels, about 90% US | `native_region`: US / Non-US / Unknown | Most country levels are too rare to learn from |
| capital_gain/loss: extreme skew, >90% zeros, top-code 99999 | `log1p` transform | Compresses outliers for the linear model. Trees are unaffected |
| `education` ↔ `education_num` exactly 1:1 | Drop `education` | Redundant |
| `fnlwgt` is a census sampling weight with almost no MI | Drop | It describes the survey design, not the person |
| sex, race are sensitive | Keep in the *full* set, remove in the *unaware* set | Lets Assess measure the effect of excluding them |

All transformations are **row-wise rules** (`modify()`), so no statistic is learned from data. One-hot
encoding and scaling are fitted on the **training partition only**, inside a `Pipeline`.
""")
code("""
tr, va, te = (modify(d) for d in (train_df, valid_df, test_df))
X_train, y_train = tr[FEATURES], tr[TARGET]
X_valid, y_valid = va[FEATURES], va[TARGET]
X_test, y_test = te[FEATURES], te[TARGET]

before_after = pd.DataFrame({
    "before": {"columns": train_df.shape[1] - 1, "workclass levels": train_df.workclass.nunique(dropna=False),
               "marital levels": train_df.marital_status.nunique(), "country levels": train_df.native_country.nunique(dropna=False),
               "capital_gain skew": round(train_df.capital_gain.skew(), 2), "missing cells": int(train_df.isna().sum().sum())},
    "after": {"columns": len(FEATURES), "workclass levels": tr.workclass.nunique(), "marital levels": tr.marital_group.nunique(),
              "country levels": tr.native_region.nunique(), "capital_gain skew": round(tr.log_capital_gain.skew(), 2),
              "missing cells": int(tr[FEATURES].isna().sum().sum())}})
display(before_after)
print("Full feature set:", FEATURES)
print("Unaware feature set (no sex, race):", FEATURES_UNAWARE)
pre = build_preprocessor(FEATURES).fit(X_train)
print("Encoded design matrix (train):", pre.transform(X_train).shape)
assert tr[FEATURES].isna().sum().sum() == 0 and TARGET not in FEATURES
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
sns.histplot(train_df.capital_gain[train_df.capital_gain > 0], bins=40, ax=axes[0]); axes[0].set_title("capital_gain > 0 (raw)")
sns.histplot(tr.log_capital_gain[tr.log_capital_gain > 0], bins=40, ax=axes[1]); axes[1].set_title("log1p(capital_gain) > 0")
r = tr.groupby("marital_group")[TARGET].mean().sort_values()
axes[2].barh(r.index, r.values, color="#4C72B0"); axes[2].set_title(">50K rate by derived marital_group")
savefig("s3_modify_effects")
""")
md("""
**Problems & resolutions.** Unseen categories at scoring time (e.g. a new country) are handled
by `OneHotEncoder(handle_unknown="ignore")` and by the US/Non-US grouping. The rare `Unknown` marital
fallback in `modify` guards against malformed input in the app.

**Completion criteria.** ✔ Every action traceable to an Explore finding. ✔ No missing values remain.
✔ Encoders fitted on train only. ✔ Two feature sets defined.

**Limitations.** Grouping native_country loses detail for large non-US groups (e.g. Mexico, about 2%).
`log1p` does not remove the top-coding at 99999.
""")

# ------------------------------------------------------------------ MODEL
md("""
---
## Phase 4: Model

**Purpose.** Fit candidate models on the training partition and tune them on the validation
partition. This is SEMMA's classic train/validate design. The test partition is used only in Assess. *Transparency note:*
the grids were widened, and some Assess analyses added, in review cycle 1, after test results had been seen. Selection
still used validation data only (see `critique_log.md`).

**Subtasks.** 4.1 Choose techniques · 4.2 Tune hyperparameters on validation · 4.3 Fit both feature
sets · 4.4 Choose the operating threshold on validation.

| Model | Role |
|---|---|
| Majority-class `DummyClassifier` | **Baseline**: accuracy 0.76, PR-AUC = prevalence |
| Logistic regression | Interpretable linear model (SAS *Regression* node analogue) |
| Decision tree | Interpretable non-linear rules (SAS *Decision Tree* node) |
| Histogram gradient boosting | High-capacity ensemble (SAS *Gradient Boosting* node) |

**Pre-declared rules.** (1) Hyperparameters and the algorithm are chosen by **validation PR-AUC**.
(2) The **unaware** (no sex, no race) version of the chosen algorithm is deployed *unless* it loses
more than 0.01 validation PR-AUC compared with the full version. (3) The threshold maximises validation F1.
""")
code("""
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

algos = {
    "Baseline (majority)": (DummyClassifier(strategy="prior"), {}),
    "Logistic regression": (LogisticRegression(max_iter=3000), {"C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    "Decision tree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                      {"max_depth": [4, 6, 8, 10, 12, 16, 20, 30], "min_samples_leaf": [10, 50, 100, 200]}),
    # early_stopping is set explicitly: sklearn's default 'auto' silently switches it on above 10,000 rows,
    # which would make max_iter an upper bound only and hold back 10% of the training rows.
    "Gradient boosting": (HistGradientBoostingClassifier(random_state=RANDOM_STATE, early_stopping=False),
                          {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [7, 15, 31], "max_iter": [200, 400, 800]}),
}
tuning_rows, best = [], {}
for fs_name, feats in [("full", FEATURES), ("unaware", FEATURES_UNAWARE)]:
    for name, (est, grid) in algos.items():
        for params in ParameterGrid(grid):
            t0 = time.time()
            pipe = Pipeline([("pre", build_preprocessor(feats)), ("clf", clone(est).set_params(**params))])
            pipe.fit(X_train[feats], y_train)
            pv = pipe.predict_proba(X_valid[feats])[:, 1]
            score = average_precision_score(y_valid, pv)
            tuning_rows.append({"features": fs_name, "model": name, "params": str(params), "valid_pr_auc": score,
                                "valid_roc_auc": roc_auc_score(y_valid, pv),
                                "fit_s": round(time.time() - t0, 2)})
            if (fs_name, name) not in best or score > best[(fs_name, name)]["valid_pr_auc"]:
                best[(fs_name, name)] = {"pipe": pipe, "params": params, "valid_pr_auc": score, "valid_proba": pv}
tuning = pd.DataFrame(tuning_rows)
print("Configurations evaluated on the validation partition:", len(tuning))
with pd.option_context("display.max_colwidth", None):
    display(tuning.sort_values("valid_pr_auc", ascending=False).groupby(["features", "model"]).head(1).round(4))
# Grid-edge check: is a chosen value the smallest/largest value in its grid?
for fs in ["full", "unaware"]:
    for name, (est, grid) in algos.items():
        if not grid: continue
        bp = best[(fs, name)]["params"]
        edges = [k for k, v in bp.items() if len(grid[k]) > 1 and v in (min(grid[k]), max(grid[k]))]
        print(f"{name} ({fs}): best {bp} | at grid edge: {edges or 'none'}")
# How flat is the boosting optimum? Spread of validation PR-AUC over the 5 best configurations per feature set
gbt = tuning[tuning.model == "Gradient boosting"].sort_values("valid_pr_auc", ascending=False).groupby("features").head(5)
with pd.option_context("display.max_colwidth", None):
    display(gbt[["features", "params", "valid_pr_auc"]].round(4))
# Beyond-edge probe for the deployed (unaware) boosting model: step past the grid edge along the ridge (validation only)
probe = []
for lr, it in [(0.1, 100), (0.1, 150), (0.15, 150), (0.2, 100), (0.3, 100)]:
    pp = clone(best[("unaware", "Gradient boosting")]["pipe"]).set_params(clf__learning_rate=lr, clf__max_iter=it)
    pp.fit(X_train[FEATURES_UNAWARE], y_train)
    probe.append({"learning_rate": lr, "trees": it, "valid_pr_auc": average_precision_score(y_valid, pp.predict_proba(X_valid[FEATURES_UNAWARE])[:, 1])})
print("Beyond-edge probe (unaware GB, leaves 15); grid optimum = %.4f" % best[("unaware", "Gradient boosting")]["valid_pr_auc"])
display(pd.DataFrame(probe).round(4))
gb = best[("unaware", "Gradient boosting")]["pipe"].named_steps["clf"]
print("Gradient boosting (unaware): early_stopping =", gb.early_stopping, "| iterations actually fitted (n_iter_) =", gb.n_iter_)
""")
code("""
fig, ax = plt.subplots(figsize=(8, 4))
dt = tuning[(tuning.model == "Decision tree") & (tuning.features == "full")].copy()
dt["max_depth"] = dt.params.str.extract(r"'max_depth': (\\d+)").astype(int)
dt["leaf"] = dt.params.str.extract(r"'min_samples_leaf': (\\d+)").astype(int)
for leaf, g in dt.groupby("leaf"):
    ax.plot(g.max_depth, g.valid_pr_auc, "o-", label=f"min_samples_leaf={leaf}")
ax.set(xlabel="max_depth", ylabel="validation PR-AUC", title="Decision tree complexity tuning on the validation partition"); ax.legend()
savefig("s4_tree_tuning")
""")
code("""
# Validation summary and the pre-declared selection rules
vrows = []
for (fs, name), b in best.items():
    vrows.append({"features": fs, "model": name, "params": b["params"], **classification_metrics(y_valid, b["valid_proba"])})
vtable = pd.DataFrame(vrows).set_index(["model", "features"]).sort_index()
with pd.option_context("display.max_colwidth", None):
    display(vtable[["params", "roc_auc", "pr_auc", "f1", "accuracy", "brier"]].round(4))

full_scores = {m: best[("full", m)]["valid_pr_auc"] for m in algos if m != "Baseline (majority)"}
selected_algo = max(full_scores, key=full_scores.get)
loss = best[("full", selected_algo)]["valid_pr_auc"] - best[("unaware", selected_algo)]["valid_pr_auc"]
selected_fs = "unaware" if loss <= 0.01 else "full"
print(f"Rule 1 -> algorithm: {selected_algo} (validation PR-AUC {full_scores[selected_algo]:.4f})")
print(f"Rule 2 -> PR-AUC loss from removing sex & race: {loss:+.4f} -> deploy '{selected_fs}' feature set")

sel = best[(selected_fs, selected_algo)]
SEL_FEATURES = FEATURES if selected_fs == "full" else FEATURES_UNAWARE
grid_t = np.round(np.arange(0.05, 0.95, 0.01), 2)
f1s = [classification_metrics(y_valid, sel["valid_proba"], t)["f1"] for t in grid_t]
THRESHOLD = float(grid_t[int(np.argmax(f1s))])
thresholds = {}
for key, b in best.items():
    f = [classification_metrics(y_valid, b["valid_proba"], t)["f1"] for t in grid_t]
    thresholds[key] = 0.5 if key[1].startswith("Baseline") else float(grid_t[int(np.argmax(f))])
print(f"Rule 3 -> F1-optimal validation threshold for the selected model: {THRESHOLD:.2f}")
print("F1-optimal validation thresholds for all models:", {f"{k[1]} ({k[0]})": v for k, v in thresholds.items()})
""")
code("""
from sklearn.tree import plot_tree
tree_pipe = best[("full", "Decision tree")]["pipe"]
plt.figure(figsize=(20, 7))
plot_tree(tree_pipe.named_steps["clf"], max_depth=2, feature_names=list(tree_pipe.named_steps["pre"].get_feature_names_out()),
          class_names=["<=50K", ">50K"], filled=True, impurity=False, proportion=True, fontsize=9)
plt.title("Top of the tuned decision tree (first 3 levels)")
savefig("s4_decision_tree_top")
from sklearn.tree import export_text
print(export_text(tree_pipe.named_steps["clf"], feature_names=list(tree_pipe.named_steps["pre"].get_feature_names_out()), max_depth=1))
lr_pipe = best[("full", "Logistic regression")]["pipe"]
co = pd.Series(lr_pipe.named_steps["clf"].coef_[0], index=lr_pipe.named_steps["pre"].get_feature_names_out()).sort_values()
display(pd.concat([co.head(6), co.tail(6)]).round(3).to_frame("LR coefficient (log-odds)"))
""")
obs("model")
md("""
**Problems & resolutions.** (1) Deep unpruned trees overfit. The depth/leaf grid on validation shows
the trade-off (figure above). **Grid edges:** the grid-edge check above lists every tuned value that sits at the
smallest or largest grid value. In review cycle 1 the grids were widened (on validation only). The tree's optimum is
now interior. Boosting still sits on an edge, along the usual learning-rate × iterations ridge (small rate with many
iterations, or large rate with few), where many configurations score within about 0.002 PR-AUC of each other (table
above). So the optimum is flat and further widening would change little. Boosting's `early_stopping` is set to `False`
explicitly: scikit-learn's default (`'auto'`) switches it on above 10,000 rows, which in the first version silently
stopped the "400-iteration" model at 222 iterations. (2) Using validation for many configurations makes its scores slightly
optimistic, which is why the test partition gives the final verdict. (3) Gradient boosting has no `class_weight`
here; the F1-optimal threshold compensates for the imbalance.

**Completion criteria.** ✔ Baseline + three models trained. ✔ Every configuration scored on validation
(table). ✔ Pre-declared rules applied mechanically. ✔ Threshold fixed before the test partition is touched.

**Limitations.** A single validation split (not CV). The *absolute* PR-AUC of one configuration on a 6.5k partition has
sampling noise of about ±0.015 (cf. the test bootstrap CI). *Differences* between configurations scored on the same rows are much less
noisy (paired), and refitting with other subsamples or seeds moves PR-AUC by about ±0.003 (learning curve).
""")

# ------------------------------------------------------------------ ASSESS
md("""
---
## Phase 5: Assess

**Purpose.** Evaluate the models on data they have never influenced (test partition), compare them,
check reliability (uncertainty, calibration, sample adequacy) and assess **who** the model works for.

**Subtasks.** 5.1 Test-partition comparison of all models · 5.2 ROC, PR, lift/gains, calibration · 5.3
Uncertainty (bootstrap) · 5.4 Sample-size adequacy (learning curve) · 5.5 Variable importance · 5.6 Demographic
subgroup assessment (incl. sex × race) · 5.7 Proxy analysis and mitigation experiment · 5.8 Bias and ethics discussion · 5.9 Decision.
""")
code("""
rows, test_proba = [], {}
for (fs, name), b in best.items():
    feats = FEATURES if fs == "full" else FEATURES_UNAWARE
    p = b["pipe"].predict_proba(X_test[feats])[:, 1]
    test_proba[(fs, name)] = p
    rows.append({"model": name, "features": fs, **classification_metrics(y_test, p, thresholds[(fs, name)])})
test_table = pd.DataFrame(rows).set_index(["model", "features"]).sort_index()
test_table["ece"] = [expected_calibration_error(y_test, test_proba[(fs, m)]) for (m, fs) in test_table.index]
display(test_table[["threshold", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "ece"]].round(4))
""")
code("""
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
yt = y_test.to_numpy()
for name in ["Logistic regression", "Decision tree", "Gradient boosting"]:
    p = test_proba[(selected_fs, name)]
    fpr, tpr, _ = roc_curve(yt, p); pr, rc, _ = precision_recall_curve(yt, p)
    axes[0, 0].plot(fpr, tpr, label=f"{name} (AUC {test_table.loc[(name, selected_fs), 'roc_auc']:.3f})")
    axes[0, 1].plot(rc, pr, label=f"{name} (AP {test_table.loc[(name, selected_fs), 'pr_auc']:.3f})")
    order = np.argsort(-p); deciles = np.array_split(order, 10)
    lift = [yt[d].mean() / yt.mean() for d in deciles]
    axes[1, 0].plot(range(1, 11), lift, "o-", label=name)
    frac, mp = calibration_curve(yt, p, n_bins=10, strategy="quantile")
    axes[1, 1].plot(mp, frac, "o-", label=name)
axes[0, 0].plot([0, 1], [0, 1], "k:"); axes[0, 0].set(title=f"ROC (test, {selected_fs} features)", xlabel="FPR", ylabel="TPR")
axes[0, 1].axhline(yt.mean(), color="k", ls=":"); axes[0, 1].set(title="Precision-recall (test)", xlabel="recall", ylabel="precision")
axes[1, 0].axhline(1, color="k", ls=":"); axes[1, 0].set(title="Lift by score decile (test)", xlabel="decile (1 = highest scores)", ylabel="lift")
axes[1, 1].plot([0, 1], [0, 1], "k:"); axes[1, 1].set(title="Calibration (test)", xlabel="mean predicted", ylabel="observed >50K rate")
for ax in axes.ravel(): ax.legend(fontsize=8)
savefig("s5_roc_pr_lift_calibration")
lift_tab = {}
for name in ["Logistic regression", "Decision tree", "Gradient boosting"]:
    order = np.argsort(-test_proba[(selected_fs, name)])
    lift_tab[name] = [yt[d].mean() / yt.mean() for d in np.array_split(order, 10)]
display(pd.DataFrame(lift_tab, index=[f"decile {i}" for i in range(1, 11)]).round(2).T)
""")
code("""
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score
p_sel = test_proba[(selected_fs, selected_algo)]
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(yt, (p_sel >= THRESHOLD).astype(int), display_labels=["<=50K", ">50K"], cmap="Blues", colorbar=False, ax=ax)
ax.grid(False); ax.set_title(f"{selected_algo} ({selected_fs}) @ {THRESHOLD:.2f}")
savefig("s5_confusion_matrix")

# 5.3 bootstrap CIs (1000 resamples) for the selected model and paired differences
rng = np.random.default_rng(RANDOM_STATE); B = 1000
idx = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]
def boot(p):
    return np.array([[roc_auc_score(yt[i], p[i]), average_precision_score(yt[i], p[i])] for i in idx])
b_sel = boot(p_sel)
ci = {"selected ROC-AUC": np.percentile(b_sel[:, 0], [2.5, 97.5]), "selected PR-AUC": np.percentile(b_sel[:, 1], [2.5, 97.5])}
thr_boot = np.array([[classification_metrics(yt[i], p_sel[i], THRESHOLD)[k] for k in ("precision", "recall", "f1", "accuracy")] for i in idx])
for j, k in enumerate(("precision", "recall", "f1", "accuracy")):
    ci[f"selected {k} @ {THRESHOLD:.2f}"] = np.percentile(thr_boot[:, j], [2.5, 97.5])
for other in [("full", "Logistic regression"), ("full", "Decision tree"), ("full", selected_algo)]:
    if other == (selected_fs, selected_algo): continue
    d = b_sel[:, 1] - boot(test_proba[other])[:, 1]
    ci[f"dPR-AUC selected - {other[1]} ({other[0]})"] = np.percentile(d, [2.5, 97.5])
ece_boot = np.array([expected_calibration_error(yt[i], p_sel[i]) for i in idx[:300]])
ci["selected ECE (10 equal-width bins)"] = np.percentile(ece_boot, [2.5, 97.5])
# Paired comparison of the deployed (unaware) model with the same algorithm using sex & race, at their own thresholds
other_fs = "full" if selected_fs == "unaware" else "unaware"
p_oth, t_oth = test_proba[(other_fs, selected_algo)], thresholds[(other_fs, selected_algo)]
pair = np.array([[classification_metrics(yt[i], p_sel[i], THRESHOLD)[k] - classification_metrics(yt[i], p_oth[i], t_oth)[k]
                  for k in ("f1", "recall", "accuracy")] for i in idx[:500]])
for j, k in enumerate(("f1", "recall", "accuracy")):
    ci[f"d{k} selected ({selected_fs}) - {other_fs}"] = np.percentile(pair[:, j], [2.5, 97.5])
display(pd.DataFrame(ci, index=["2.5%", "97.5%"]).T.round(4))
""")
md("""
**Scope of these intervals.** The bootstrap resamples *test records* for fixed, already-fitted models. It captures
test-sample uncertainty only, not the variability from re-drawing the training partition or re-fitting with another seed.
The learning-curve cell below gives a rough idea of the seed/subsample variability (standard deviation across 3 subsamples).
""")
code("""
# 5.4 Was the training sample large enough? Learning curve on the validation partition.
# Same fixed training regime at every size (no early stopping); 3 random subsamples per size (seed variability).
sizes = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
lc = []
for frac in sizes:
    for seed in ([0, 1, 2] if frac < 1 else [0]):
        sub = X_train.sample(frac=frac, random_state=seed) if frac < 1 else X_train
        for name in ["Logistic regression", selected_algo]:
            pipe = clone(best[(selected_fs, name)]["pipe"]).fit(sub[SEL_FEATURES], y_train.loc[sub.index])
            lc.append({"train_rows": len(sub), "seed": seed, "model": name,
                       "valid_pr_auc": average_precision_score(y_valid, pipe.predict_proba(X_valid[SEL_FEATURES])[:, 1])})
lc = pd.DataFrame(lc)
plt.figure(figsize=(7, 4)); sns.lineplot(data=lc, x="train_rows", y="valid_pr_auc", hue="model", marker="o", errorbar="sd")
plt.xscale("log"); plt.title("Learning curve: validation PR-AUC vs training-sample size (band = SD over 3 subsamples)")
savefig("s5_learning_curve")
display(lc.groupby(["train_rows", "model"]).valid_pr_auc.agg(["mean", "std", "count"]).unstack("model").round(4))
""")
code("""
# 5.5 Variable importance of the selected model (permutation on test, PR-AUC drop)
from sklearn.inspection import permutation_importance
pi = permutation_importance(sel["pipe"], X_test[SEL_FEATURES], y_test, scoring="average_precision", n_repeats=10,
                            random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=SEL_FEATURES).sort_values()
plt.figure(figsize=(7, 4.5)); plt.barh(imp.index, imp.values, xerr=pi.importances_std[np.argsort(pi.importances_mean)], color="#55A868")
plt.title(f"Permutation importance: {selected_algo} ({selected_fs})"); plt.xlabel("PR-AUC drop")
savefig("s5_permutation_importance")
display(pd.DataFrame({"mean PR-AUC drop": pi.importances_mean, "sd (permutation repeats)": pi.importances_std},
                     index=SEL_FEATURES).sort_values("mean PR-AUC drop", ascending=False).round(4))
""")
md("""
### 5.6 Demographic subgroup assessment
Metrics per group on the **test partition** at the deployed threshold:
* **Selection rate** P(ŷ=1): basis of *demographic parity*.
* **TPR** (recall among true >50K): basis of *equal opportunity*.
* **FPR** (false alarms among true ≤50K): together with TPR gives *equalized odds*.
* **Precision**: when the model predicts >50K, how often it is right, per group (predictive parity).
* **ROC-AUC within group**: ranking quality inside each group.

When base rates differ between groups, as they do here, an informative classifier cannot be calibrated within groups
*and* have equal error rates (FPR and FNR) across them (Kleinberg et al., 2016; Chouldechova, 2017). Because a group's
selection rate = TPR·base rate + FPR·(1 − base rate), equal selection rates *and* equal TPR and FPR are only compatible
for an uninformative classifier (TPR = FPR) when base rates differ. Equal opportunity (TPR only) and demographic parity
*can* hold together, but only with group-specific false-positive rates. So the goal is to *measure and report*
the trade-offs, not to claim "fairness". The Wilson intervals describe each group's own uncertainty. Non-overlapping intervals
imply a difference, but overlapping ones do *not* imply its absence. Group *differences* that are claimed (sex gaps, ablation and
mitigation changes) are therefore tested with paired bootstrap CIs of the difference.
""")
code("""
test_groups = {"sex": te["sex"].to_numpy(), "race": te["race"].to_numpy(),
               "age band": age_band(te["age"]).astype(str).to_numpy()}
fair_rows, group_tables = [], {}
for fs in ["full", "unaware"]:
    p = test_proba[(fs, selected_algo)]
    t = thresholds[(fs, selected_algo)]
    for attr, g in test_groups.items():
        gm = group_metrics(yt, p, g, t)
        group_tables[(fs, attr)] = gm
        fair_rows.append({"features": fs, "attribute": attr, **fairness_summary(gm)})
AGE_ORDER = ["17-25", "26-35", "36-45", "46-55", "56-65", "66+"]
for attr in test_groups:
    gm = group_tables[(selected_fs, attr)].copy()
    if attr == "age band": gm = gm.loc[AGE_ORDER]
    sel_n = (gm.selection_rate * gm.n).round().astype(int); tp_n = (gm.tpr * gm.n_pos).round().astype(int)
    gm["selection 95% CI"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in (wilson_ci(k, n) for k, n in zip(sel_n, gm.n))]
    gm["TPR 95% CI"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in (wilson_ci(k, n) for k, n in zip(tp_n, gm.n_pos))]
    print(f"=== {attr} ({selected_fs} model, threshold {THRESHOLD:.2f}; Wilson 95% CIs) ===")
    display(gm.round(3))
fair = pd.DataFrame(fair_rows).set_index(["attribute", "features"]).sort_index()
print("Disparity summary (full vs unaware model), all groups:")
display(fair.round(3))
# Sensitivity view (added after the test results were inspected, see critique log): max-min gaps restricted to groups
# with >= 30 positives. It is NOT a replacement for the per-group CIs above: it drops the 17-25 band (27 positives,
# TPR 1/3), which is among the worst-served groups.
robust = {attr: fairness_summary(group_tables[(selected_fs, attr)].query("n_pos >= 30")) for attr in test_groups}
print(f"Sensitivity: disparity summary ({selected_fs} model), only groups with >= 30 positives in test:")
display(pd.DataFrame(robust).T.round(3))
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
for ax, attr in zip(axes, test_groups):
    gm = group_tables[(selected_fs, attr)]
    if attr == "age band": gm = gm.loc[AGE_ORDER]
    x = np.arange(len(gm))
    for k, (col, denom, off, colour) in enumerate([("selection_rate", "n", -0.15, "#4C72B0"), ("tpr", "n_pos", 0.15, "#DD8452")]):
        cnt = (gm[col] * gm[denom]).round().astype(int)
        lo, hi = np.array([wilson_ci(c, n) for c, n in zip(cnt, gm[denom])]).T
        ax.errorbar(x + off, gm[col], yerr=[gm[col] - lo, hi - gm[col]], fmt="o", capsize=3, color=colour, label=col)
    ax.scatter(x - 0.15, gm.base_rate, marker="_", s=300, color="k", label="base rate", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(gm.index, rotation=30 if attr != "sex" else 0)
    ax.set_title(f"{attr} ({selected_fs} model): selection rate and TPR, 95% Wilson CIs"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
savefig("s5_subgroup_metrics")
""")
code("""
# Uncertainty of the sex gaps (bootstrap) - are they larger than sampling noise?
sx = test_groups["sex"]; gaps = []
for i in idx[:500]:
    gm = group_metrics(yt[i], p_sel[i], sx[i], THRESHOLD)
    gaps.append([gm.loc["Male", "selection_rate"] - gm.loc["Female", "selection_rate"],
                 gm.loc["Male", "tpr"] - gm.loc["Female", "tpr"], gm.loc["Male", "fpr"] - gm.loc["Female", "fpr"]])
gaps = np.array(gaps)
display(pd.DataFrame(np.percentile(gaps, [2.5, 50, 97.5], axis=0).T, index=["selection-rate gap (M-F)", "TPR gap (M-F)", "FPR gap (M-F)"],
                     columns=["2.5%", "median", "97.5%"]).round(3))
""")
code("""
# 5.7 Proxy analysis: can the 'unaware' features reconstruct sex? If yes, dropping sex does not remove its information.
proxy = Pipeline([("pre", build_preprocessor(FEATURES_UNAWARE)), ("clf", LogisticRegression(max_iter=3000))])
proxy.fit(X_train[FEATURES_UNAWARE], (tr.sex == "Female").astype(int))
auc_sex = roc_auc_score((te.sex == "Female").astype(int), proxy.predict_proba(X_test[FEATURES_UNAWARE])[:, 1])
proxy_no_rel = Pipeline([("pre", build_preprocessor([f for f in FEATURES_UNAWARE if f != "relationship"])), ("clf", LogisticRegression(max_iter=3000))])
proxy_no_rel.fit(X_train[[f for f in FEATURES_UNAWARE if f != "relationship"]], (tr.sex == "Female").astype(int))
auc_sex_norel = roc_auc_score((te.sex == "Female").astype(int), proxy_no_rel.predict_proba(X_test[[f for f in FEATURES_UNAWARE if f != "relationship"]])[:, 1])
print(f"ROC-AUC predicting sex from the unaware features: {auc_sex:.3f} (without 'relationship': {auc_sex_norel:.3f})")

# Ablation: does the sex disparity come FROM these proxies? Re-fit the selected configuration without them,
# choose each variant's own F1 threshold on validation, evaluate on test.
abl, abl_scores = {}, {}
for label, drop in [("unaware (deployed)", []), ("- relationship", ["relationship"]),
                    ("- relationship - marital_group", ["relationship", "marital_group"])]:
    feats = [f for f in SEL_FEATURES if f not in drop]
    pipe = clone(sel["pipe"]).set_params(pre=build_preprocessor(feats)).fit(X_train[feats], y_train)
    pv, pt = pipe.predict_proba(X_valid[feats])[:, 1], pipe.predict_proba(X_test[feats])[:, 1]
    t = float(grid_t[int(np.argmax([classification_metrics(y_valid, pv, tt)["f1"] for tt in grid_t]))])
    gm = group_metrics(yt, pt, test_groups["sex"], t); m = classification_metrics(yt, pt, t)
    abl_scores[label] = (pt, t)
    abl[label] = {"threshold": t, "test PR-AUC": m["pr_auc"], "test F1": m["f1"],
                  "selection gap (M-F)": gm.loc["Male", "selection_rate"] - gm.loc["Female", "selection_rate"],
                  "TPR male": gm.loc["Male", "tpr"], "TPR female": gm.loc["Female", "tpr"],
                  "TPR gap (M-F)": gm.loc["Male", "tpr"] - gm.loc["Female", "tpr"],
                  "FPR gap (M-F)": gm.loc["Male", "fpr"] - gm.loc["Female", "fpr"]}
print("Proxy-removal ablation (each variant re-fitted with the deployed hyperparameters - not re-tuned - and its own validation threshold):")
display(pd.DataFrame(abl).round(3))

def sex_gaps(p, t, i):
    gm = group_metrics(yt[i], p[i], test_groups["sex"][i], t)
    return np.array([gm.loc["Male", c] - gm.loc["Female", c] for c in ("selection_rate", "tpr", "fpr")])
base_p, base_t = abl_scores["unaware (deployed)"]
dci = {}
for label in ["- relationship", "- relationship - marital_group"]:
    p_v, t_v = abl_scores[label]
    d = np.array([sex_gaps(p_v, t_v, i) - sex_gaps(base_p, base_t, i) for i in idx[:500]])
    for j, name in enumerate(["selection gap", "TPR gap", "FPR gap"]):
        dci[f"{label}: change in {name}"] = np.percentile(d[:, j], [2.5, 97.5])
print("Paired bootstrap 95% CIs (500 test resamples) of the change in each sex gap vs the deployed model:")
display(pd.DataFrame(dci, index=["2.5%", "97.5%"]).T.round(3))
""")
code("""
# Intersectional view (sex x race) - shown with group sizes because many cells are small
inter = te["sex"] + " / " + te["race"]
gi = group_metrics(yt, p_sel, inter.to_numpy(), THRESHOLD)
display(gi[["n", "n_pos", "base_rate", "selection_rate", "tpr", "fpr", "precision"]].round(3))
""")
md("""
### 5.7b Mitigation experiment: group-specific thresholds (post-processing for equal opportunity)
To show the trade-off concretely, we choose a **separate threshold per sex on the validation partition** so that
each group's TPR matches the overall validation TPR of the single-threshold model (Hardt et al., 2016). We then
evaluate on test. This uses `sex` at decision time, which may itself be unlawful in some domains. It is shown
for assessment only and is **not** adopted for the scoring interface.
""")
code("""
pv_sel = sel["valid_proba"]; sex_v = va["sex"].to_numpy(); sex_t = te["sex"].to_numpy()
target_tpr = classification_metrics(y_valid, pv_sel, THRESHOLD)["recall"]
grp_thr = {}
for g in ["Male", "Female"]:
    m = sex_v == g
    cands = [(abs(classification_metrics(y_valid[m], pv_sel[m], t)["recall"] - target_tpr), t) for t in grid_t]
    grp_thr[g] = float(min(cands)[1])
pred_adj = np.where(sex_t == "Male", p_sel >= grp_thr["Male"], p_sel >= grp_thr["Female"]).astype(float)
compare = {}
for label, score_vec, thr in [("single threshold", p_sel, THRESHOLD), ("per-sex thresholds", pred_adj, 0.5)]:
    gm = group_metrics(yt, score_vec, sex_t, thr)
    m_all = classification_metrics(yt, score_vec, thr)
    compare[label] = {"overall F1": m_all["f1"], "overall accuracy": m_all["accuracy"],
                      "TPR gap (M-F)": gm.loc["Male", "tpr"] - gm.loc["Female", "tpr"],
                      "FPR gap (M-F)": gm.loc["Male", "fpr"] - gm.loc["Female", "fpr"],
                      "selection-rate gap (M-F)": gm.loc["Male", "selection_rate"] - gm.loc["Female", "selection_rate"],
                      "precision gap (M-F)": gm.loc["Male", "precision"] - gm.loc["Female", "precision"]}
print("Per-sex thresholds chosen on validation:", grp_thr, "| target TPR:", round(target_tpr, 3))
display(pd.DataFrame(compare).round(3))
""")
obs("assess")
md("""
### 5.8 Bias and ethical limitations
* **Historical bias in the label.** The target reflects 1994 pay structures, including the gender pay
  gap. A model that predicts this label accurately *reproduces* those structures. High accuracy is not evidence of fairness.
* **Fairness through unawareness is insufficient, and removing proxies is a trade-off, not a fix.** Removing `sex` and
  `race` changed the disparities little. Removing `relationship` as well *widened* the TPR gap. Removing `relationship` and
  `marital_group` narrowed the selection-rate and FPR gaps, but cost 0.067 PR-AUC, and its effect on the TPR gap is
  undetermined (see the ablation CIs). Where the remaining disparity comes from (base rates, other attributes, their
  interaction) was **not** decomposed here, so no causal attribution is claimed.
* **Competing criteria.** Base rates differ (about 11% for women vs about 31% for men in training). Equal selection rates
  would need different treatment of the groups. Calibration and equal error rates cannot both hold for an informative model. Choosing between them is a policy decision for the
  people the model affects, not a technical one.
* **Small groups.** Amer-Indian-Eskimo (71 test records) and Other (39) have only a handful of positives (see
  `n_pos`). Their metrics, including the extreme TPR values that dominate the race-level equal-opportunity
  difference, have very wide uncertainty and must not be over-interpreted. The same applies to the 17–25 age band,
  which has very few >50K earners.
* **Temporal and population shift.** Incomes from 1994 in nominal dollars; $50K then is about $105K in 2024
  dollars (CPI). The model must not be used on current populations without re-collection and revalidation.
* **Appropriate use.** Suitable for teaching, aggregate analysis or low-stakes marketing segmentation. **Not
  suitable** for decisions about individuals' credit, employment, housing or benefits. Such use would need
  legal review (e.g. anti-discrimination law), explicit fairness constraints and human oversight.
* **Possible mitigations (not applied here).** Group-specific thresholds (post-processing for equal opportunity),
  reweighting or in-processing constraints, and collecting better and more current data. Each trades off
  overall accuracy and has its own legal implications.

### 5.9 Assessment decision
""")
code("""
s = test_table.loc[(selected_algo, selected_fs)]
base = test_table.loc[("Baseline (majority)", selected_fs)]
decision = pd.DataFrame([
    ("Validation ROC-AUC >= 0.85", f"{vtable.loc[(selected_algo, selected_fs), 'roc_auc']:.3f}", vtable.loc[(selected_algo, selected_fs), 'roc_auc'] >= 0.85),
    ("Test ROC-AUC >= 0.85", f"{s.roc_auc:.3f}", s.roc_auc >= 0.85),
    ("PR-AUC clearly above baseline (margin > 0.20)", f"{s.pr_auc:.3f} vs {base.pr_auc:.3f}", s.pr_auc > base.pr_auc + 0.2),
    ("F1 above baseline", f"{s.f1:.3f} vs {base.f1:.3f}", s.f1 > base.f1),
    ("Subgroup assessment documented", "sex, race, age band", True),
], columns=["criterion", "observed", "met"])
display(decision)
print(f"Model carried forward to scoring: {selected_algo}, '{selected_fs}' features, threshold {THRESHOLD:.2f}")
""")
md("""
**Problems & resolutions (Assess).** (1) The race-level disparity summary is dominated by groups with fewer than
15 positives. Per-group Wilson CIs were added in review cycle 1 and are the primary evidence. The ≥ 30-positives summary is
a sensitivity view. (2) The single threshold produces both a selection-rate gap and a TPR gap. Equalising TPR with
per-sex thresholds left a selection gap and widened the precision gap. The experiment quantifies the trade-off instead of
claiming a "fair" model. (3) The validation partition was used for many configurations, so model choice was confirmed on the
test partition with paired bootstrap differences. (4) Review cycle 1 found that boosting's default early stopping was
silently active, that ECE mis-handled tied scores, and that the proxy explanation was untested. All three were fixed: explicit
`early_stopping=False`, value-binned ECE, and the proxy-removal ablation above.

**Completion criteria.** ✔ All models assessed on test with ROC/PR/lift/calibration. ✔ Bootstrap CIs for ranking
and threshold metrics. ✔ Learning curve shows the sample is adequate for model comparison (boosting not saturated). ✔ Variable importance. ✔ Subgroup metrics for sex,
race, age and sex × race. ✔ Disparity measures with bootstrap CIs for sex. ✔ Proxy analysis. ✔ Mitigation trade-off
quantified. ✔ Ethics discussion. ✔ Pre-declared success criteria evaluated.

**Limitations (Assess).** One test partition. Fairness metrics are observational and inherit label bias. Small
groups are uncertain. Permutation importance on correlated features shares credit unevenly.
""")

# ------------------------------------------------------------------ SCORING
md("""
---
## Beyond SEMMA: scoring interface
SEMMA ends at Assess. To make the result usable we export a scoring artifact and two interfaces:
`app/streamlit_app.py` (interactive form + CSV batch scoring with an explicit use warning) and
`app/batch_score.py` (CLI). Neither is deployed publicly.
""")
code("""
import joblib
from datetime import date
model_path = MODEL_DIR / "income_model.joblib"
joblib.dump(sel["pipe"], model_path, compress=3)
meta = {
    "model_name": selected_algo, "feature_set": selected_fs, "features": SEL_FEATURES,
    "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in sel["params"].items()},
    "threshold": THRESHOLD, "threshold_rule": "max F1 on validation partition",
    "partitions": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
    "test_metrics": {k: float(s[k]) for k in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]},
    "fairness_test": {attr: {k: float(v) for k, v in fair.loc[(attr, selected_fs)].items()} for attr in test_groups},
    "intended_use": "Teaching / aggregate analysis. Not for decisions about individuals (credit, employment, housing, benefits).",
    "data_vintage": "1994 US Census extract",
    "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__},
    "created": str(date.today()),
}
(MODEL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2))
test_table.round(4).to_csv(MODEL_DIR / "test_metrics_all_models.csv")
tuning.round(4).to_csv(MODEL_DIR / "validation_tuning_log.csv", index=False)
fair.round(4).to_csv(MODEL_DIR / "fairness_summary.csv")
sg = pd.concat({f"{fs}|{a}": g for (fs, a), g in group_tables.items()})
for col, denom in [("selection_rate", "n"), ("tpr", "n_pos")]:
    ci_ = [wilson_ci(round(r[col] * r[denom]), int(r[denom])) for _, r in sg.iterrows()]
    sg[f"{col}_ci_low"], sg[f"{col}_ci_high"] = [c[0] for c in ci_], [c[1] for c in ci_]
sg.round(4).to_csv(MODEL_DIR / "subgroup_metrics.csv")

reloaded = joblib.load(model_path)
assert np.allclose(reloaded.predict_proba(X_test[SEL_FEATURES])[:, 1], p_sel)
raw_rows = test_df.iloc[:5].drop(columns=TARGET)                   # raw schema -> validate + modify -> model (the app's path)
served = reloaded.predict_proba(prepare_for_scoring(raw_rows)[SEL_FEATURES])[:, 1]
assert np.allclose(served, p_sel[:5])
print("Saved and reloaded", model_path.name, f"({model_path.stat().st_size/1e3:.0f} kB); raw-row scoring path verified:", served.round(3))
""")

md("---\n## Findings")
obs("findings", "Findings")
md("""
## Limitations
* 1994 data in nominal dollars, a single country, and the extract was filtered by its creators.
* Census labels encode historical inequities, so predictive accuracy is not fairness.
* A single validation split was used for tuning (SEMMA-style). CV would reduce selection noise.
* Subgroup metrics for small race groups (Amer-Indian-Eskimo 8, Other 7 positives in test) are not interpretable.
  The sex × race table is shown, but most intersectional cells have fewer than 60 positives, so their rates are descriptive only.
* The scorer rejects values outside the observed 1994 ranges and unknown category levels (`validate_input`). It cannot
  detect a *distribution* shift in valid-looking inputs (e.g. 2020s incomes in nominal 1994 dollars).
* Grid edges: boosting's best settings lie on the learning-rate × iterations ridge at the grid edge (§4). The optimum is
  flat, and the selection between algorithms would not change (ΔPR-AUC vs LR is about +0.08 to +0.11).
* Uncertainty: bootstrap intervals cover test-sample noise only. The learning curve's 3 subsamples suggest seed/subsample
  variability of about ±0.003 PR-AUC at full size for boosting.
* The fairness metrics use the census `sex` and `race` codings (binary sex; five race categories) and inherit their
  limitations.

## Conclusion
""")
obs("conclusion", "Conclusion")
md("""
## References
1. SAS Institute. *SAS Enterprise Miner: SEMMA*. SAS documentation (Getting Started with SAS Enterprise Miner).
2. Kohavi, R. (1996). Scaling up the accuracy of naive-Bayes classifiers: a decision-tree hybrid. *Proc. KDD-96*, 202–207. (Adult dataset origin.)
3. Becker, B., & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
4. Azevedo, A., & Santos, M. F. (2008). KDD, SEMMA and CRISP-DM: a parallel overview. *IADIS European Conf. Data Mining*, 182–185.
5. Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS*.
6. Kleinberg, J., Mullainathan, S., & Raghavan, M. (2016). Inherent trade-offs in the fair determination of risk scores. *arXiv:1609.05807*.
7. Chouldechova, A. (2017). Fair prediction with disparate impact. *Big Data*, 5(2), 153–163.
8. Efron, B., & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
9. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML* (expected calibration error).
10. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32 (permutation importance).
11. Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: New datasets for fair machine learning. *NeurIPS*.
12. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR* 12, 2825–2830.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = HERE / "02_SEMMA_Adult_Income.ipynb"; nbf.write(nb, out)
print("Wrote", out, "with", len(cells), "cells")
