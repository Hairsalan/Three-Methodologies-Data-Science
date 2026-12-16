"""Builds 03_KDD_Groceries.ipynb. Embeds src/groceries_kdd.py verbatim (Colab self-contained).
Run from the project folder:  python notebooks/build_notebook.py
"""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

HERE = Path(__file__).resolve().parent
SRC = (HERE.parent / "src" / "groceries_kdd.py").read_text(encoding="utf-8")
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
# Discovering Purchasing Patterns with KDD
### Kaggle Groceries dataset: Selection → Preprocessing → Transformation → Data Mining → Interpretation/Evaluation

**Research question.** *Which products are purchased together, and are these associations strong and reliable
enough to support business decisions (cross-selling, placement, promotions)?*

**Why KDD.** The KDD process (Fayyad, Piatetsky-Shapiro & Smyth, 1996) treats *data mining* as one step in a longer
process of turning raw data into **valid, novel, potentially useful and understandable** knowledge. Those four
criteria shape this notebook: the Interpretation/Evaluation phase does not stop at listing rules. It tests whether they
are **valid** (better than chance under a realistic null model) and **stable** (they replicate in a later year)
before calling them knowledge.

| KDD step (Fayyad et al.) | Section here |
|---|---|
| Understanding the domain and goals; creating the target data set | Phase 1: Selection |
| Data cleaning and preprocessing | Phase 2: Preprocessing |
| Data reduction and projection | Phase 3: Transformation |
| Choosing the task and algorithm; data mining | Phase 4: Data Mining |
| Interpreting mined patterns; consolidating discovered knowledge | Phase 5: Interpretation/Evaluation, and "Using the knowledge" (rule export, explorer app) |

**Pre-declared criteria for calling a rule *knowledge*** (fixed before mining):
1. **Support:** the itemset occurs in at least 15 baskets (rules from a handful of baskets are anecdotes).
2. **Interest:** lift > 1 (positive association).
3. **Validity:** co-occurrence exceeds a null model that preserves every basket's size and every item's frequency
   (curveball randomisation), with Benjamini–Hochberg FDR ≤ 5% over all rules tested. As declared, the test statistic was
   the Monte Carlo p-value with B = 499 randomisations. *Two amendments after the first run (see 3.6 and 5.2):*
   (a) the decision statistic became a **tail p-value** extrapolated from B = 1,999 randomisations (the larger of a normal
   and a Poisson tail), because the Monte Carlo p-value with B = 499 made BH significance practically unreachable;
   (b) at transaction level the null model keeps item frequencies **within each year**, because the data has a structural
   break at the year boundary.
4. **Stability:** the rule shows lift > 1 within 2014 *and* within 2015, measured on each year's baskets separately
   (temporal replication). In addition, rules re-mined on 2014 alone are re-measured on 2015 (5.3).

Rules meeting 1–2 are *candidate patterns*. Only rules also meeting 3–4 are reported as *validated knowledge*.
""")

md("""
## 0. Setup and data acquisition
`DATA_SOURCE`: `"auto"` uses a local file if present, otherwise the Kaggle API (if a token is configured),
otherwise a public GitHub mirror with identical content. `"kaggle"` (Colab) uploads your `kaggle.json`; it is
never committed. `"upload"` (Colab) lets you upload `Groceries_dataset.csv` manually.
""")
code("""
import sys, os, json, shutil, subprocess, warnings, platform, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import mlxtend
except ImportError:                                   # e.g. a fresh Colab runtime
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlxtend"], check=True)
    import mlxtend

warnings.filterwarnings("ignore", category=DeprecationWarning)
IN_COLAB = "google.colab" in sys.modules
PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR, FIG_DIR, MODEL_DIR = (PROJECT_DIR / d for d in ("data", "figures", "models"))
for d in (DATA_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
sns.set_theme(style="whitegrid", context="notebook")

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight"); plt.show()

print("Python", platform.python_version(), "| pandas", pd.__version__, "| mlxtend", mlxtend.__version__)
""")
md("### Project code module (exact copy of `src/groceries_kdd.py`)")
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
    up = files.upload()                              # select Groceries_dataset.csv
    (DATA_DIR / DATA_FILE).write_bytes(up[next(iter(up))])

path = get_data(DATA_DIR)
raw_bytes = path.read_bytes()
raw = load_raw(path)
print(f"Loaded {path.name}: {raw.shape[0]:,} rows x {raw.shape[1]} columns | {len(raw_bytes):,} bytes | MD5 {hashlib.md5(raw_bytes).hexdigest()}")
display(raw.head())
""")

# ------------------------------------------------------------------ SELECTION
md("""
---
## Phase 1: Selection
**Purpose.** Understand the application domain, fix the goals, and create the **target data set**: which
records, attributes, period and unit of analysis the discovery will use.

**Subtasks.** 1.1 Domain and goals · 1.2 Inventory of the available data · 1.3 Attribute and period selection ·
1.4 Unit of analysis (what is a "basket"?) · 1.5 Discovery / holdout design.

**1.1 Domain and goals.** A grocery retailer wants to know which products are bought together in order to
(a) place related products near each other, (b) design bundles and cross-promotions, and (c) recommend items.
Patterns are only useful if they are real (not chance) and stable over time, which motivates criteria 3–4 above.
""")
code("""
# 1.2 Inventory of the available data
inv = pd.DataFrame({
    "dtype": raw.dtypes.astype(str), "missing": raw.isna().sum(), "distinct": raw.nunique(),
    "example": raw.iloc[0]})
display(inv)
dates = pd.to_datetime(raw["Date"], format=DATE_FORMAT, errors="coerce")
print(f"Period: {dates.min().date()} to {dates.max().date()} | unparseable dates: {dates.isna().sum()}")
print(f"Members: {raw.Member_number.nunique():,} | distinct item labels: {raw.itemDescription.nunique()}")
print("Lines per year:", dates.dt.year.value_counts().sort_index().to_dict())
""")
code("""
# Activity over time (lines and member-days per month): is the period homogeneous enough to split by year?
tmp = raw.assign(month=dates.dt.to_period("M"), d=dates)
monthly = pd.DataFrame({"lines": tmp.groupby("month").size(),
                        "member_days": tmp.drop_duplicates(["Member_number", "d"]).groupby("month").size()})
ax = monthly.plot(figsize=(11, 3.5), marker="o", title="Monthly activity: item lines and shopping trips (member-days)")
ax.set_xlabel("month"); savefig("k1_monthly_activity")
print("Monthly shopping trips: min", monthly.member_days.min(), "max", monthly.member_days.max(),
      "| coefficient of variation %.2f" % (monthly.member_days.std() / monthly.member_days.mean()))
""")
md("""
**1.3 Attribute and period selection.** All three attributes are needed: `Member_number` and `Date` define
baskets, and `itemDescription` is the content. There is no price, quantity, store or time-of-day attribute, so
the analysis is limited to presence/absence of products. The full period (2014–2015) is selected.

**1.4 Unit of analysis.** The data has no transaction ID. Two basket definitions are possible, and they answer
different questions:

| Level | Basket = | Question answered | Use |
|---|---|---|---|
| **Transaction** (primary) | all items of one member on one date | *What is bought together in one shopping trip?* (placement, bundles) | primary |
| **Customer** (secondary) | all items of one member over the whole period | *What do the same customers buy?* (recommendation, customer profiles) | secondary |

Member + date is the standard proxy for a transaction in this dataset. It may merge two trips on the same day,
which is rare and harmless for co-occurrence. Customer-level baskets are much larger, so they produce
higher supports. But a customer who buys many products co-buys "everything", which inflates naive association
measures. That is why criterion 3 uses a null model that preserves basket sizes.

**1.5 Discovery / holdout design.** For criterion 4, rules are mined on **2014** and re-measured on **2015**.
The final rule set is mined on both years together and annotated with its validation results.
""")
obs("selection")
md("""
**Problems & resolutions.** (1) No transaction ID: member + date is used and its limitation stated. (2) No quantities or
prices: the rules describe co-occurrence, not revenue, so business value has to be argued separately.

**Completion criteria.** ✔ Goals and success criteria fixed before mining. ✔ Data inventoried (types, missing, distinct,
period). ✔ Attributes, period and basket definitions chosen with reasons. ✔ Holdout design fixed.

**Limitations.** One retailer, two years, anonymised members. The data's origin is not documented by its Kaggle
publisher, so generalisation beyond this data set is not claimed.
""")

# ------------------------------------------------------------------ PREPROCESSING
md("""
---
## Phase 2: Preprocessing
**Purpose.** Remove errors and inconsistencies that would distort baskets: missing or invalid values,
inconsistent item labels, duplicate lines, and anomalous baskets or members.

**Subtasks.** 2.1 Missing and invalid values · 2.2 Label normalisation (case, whitespace, near-duplicates) ·
2.3 Duplicate lines · 2.4 Anomalous baskets and members · 2.5 Before/after report.
""")
code("""
# 2.1-2.3 are implemented in preprocess(); first inspect what it will change
labels = raw["itemDescription"]
print("Labels with leading/trailing spaces:", int((labels != labels.str.strip()).sum()))
print("Labels containing upper-case letters:", sorted(labels[labels.str.contains("[A-Z]")].unique()))
low = labels.str.strip().str.lower()
print("Distinct labels before / after normalisation:", labels.nunique(), "/", low.nunique())

# near-duplicate labels: pairs sharing a word (manual review list)
items = sorted(low.unique())
words = {}
for it in items:
    for w in it.replace("/", " ").split():
        if len(w) > 3: words.setdefault(w, []).append(it)
shared = {w: v for w, v in words.items() if 1 < len(v) <= 6}
print("Labels sharing a word (reviewed manually):")
for w, v in sorted(shared.items()): print(f"  {w:12s}: {v}")
""")
code("""
dup_mask = raw.duplicated(REQUIRED_COLUMNS, keep=False)
dups = raw[raw.duplicated(REQUIRED_COLUMNS)]
print(f"Exact duplicate lines: {len(dups)} ({len(dups) / len(raw):.2%} of lines), "
      f"in {raw[dup_mask].groupby(['Member_number', 'Date']).ngroups} member-days")
print("Most frequent duplicated items:", dups.itemDescription.value_counts().head(5).to_dict())
print("Share of all lines for the same items:", (raw.itemDescription.value_counts(normalize=True)[dups.itemDescription.value_counts().head(5).index]).round(3).to_dict())
""")
code("""
clean, prep_report = preprocess(raw)
display(pd.Series(prep_report, name="count").to_frame())
assert clean[REQUIRED_COLUMNS].notna().all().all()
assert not clean.duplicated(REQUIRED_COLUMNS).any()
print("Distinct items after preprocessing:", clean.itemDescription.nunique())
""")
code("""
# 2.4 Anomalous baskets and members
tb = clean.groupby(["Member_number", "Date"]).itemDescription.size()
per_member = clean.groupby("Member_number").Date.nunique()
print("Items per trip: max", tb.max(), "| trips with > 8 items:", int((tb > 8).sum()))
print("Trips per member: median", per_member.median(), "| max", per_member.max(), "| members with 1 trip:", int((per_member == 1).sum()))
non_products = [i for i in clean.itemDescription.unique() if "bag" in i]
print("Non-product labels kept (decision below):", non_products,
      "| share of lines:", round(clean.itemDescription.isin(non_products).mean(), 4))
""")
obs("preprocessing")
md("""
**Problems & resolutions.**
* *Duplicate lines.* With no quantity column, a repeated (member, date, item) line most plausibly means "bought 2 units"
  or a double scan. Either way it adds nothing to a presence/absence basket, so duplicates are removed.
* *Label case.* Two labels were capitalised differently from the rest. Normalising to lower case changes no item count
  (no two labels collapse), but it makes the app's item search case-insensitive.
* *Near-duplicates.* Labels sharing a word (e.g. different kinds of milk, cheese or bags) were reviewed. They are
  different products, so none were merged. Merging them would be a product-hierarchy decision, left as an extension.
* *Non-product items.* `shopping bags` and `cling film/bags` are kept: whether a trip involves bags is itself a
  pattern. They are flagged in Interpretation.

**Completion criteria.** ✔ No missing or invalid values remain (asserted). ✔ Labels normalised and reviewed. ✔ Duplicates
analysed and removed (asserted). ✔ Basket and member anomalies examined.

**Limitations.** Same-day double trips cannot be separated. The data may already be a cleaned sample (no prices,
no returns), so other anomalies may have been removed before publication.
""")

# ------------------------------------------------------------------ TRANSFORMATION
md("""
---
## Phase 3: Transformation
**Purpose.** Project the cleaned lines into the representation the mining algorithm needs: one row per
basket, one Boolean column per item (one-hot encoding).

**Subtasks.** 3.1 Basket construction (both levels) · 3.2 One-hot encoding · 3.3 Consistency checks ·
3.4 Distribution of basket sizes and item frequencies · 3.5 Holdout matrices (2014 / 2015).
""")
code("""
baskets = {lvl: build_baskets(clean, lvl) for lvl in ("transaction", "customer")}
X = {lvl: one_hot(b) for lvl, b in baskets.items()}
for lvl in X:
    sizes = baskets[lvl].map(len)
    print(f"{lvl:11s}: {len(baskets[lvl]):,} baskets x {X[lvl].shape[1]} items | mean size {sizes.mean():.2f}, "
          f"median {sizes.median():.0f}, max {sizes.max()} | matrix density {X[lvl].to_numpy().mean():.4f}")
    # 3.3 consistency: row sums = basket sizes; total ones = distinct (basket, item) pairs
    assert (X[lvl].sum(axis=1).to_numpy() == sizes.to_numpy()).all()
key_cols = LEVEL_KEYS["transaction"]
assert X["transaction"].to_numpy().sum() == len(clean.drop_duplicates(key_cols + ["itemDescription"]))
assert X["customer"].to_numpy().sum() == len(clean.drop_duplicates(["Member_number", "itemDescription"]))
print("Consistency checks passed: row sums = basket sizes; ones = distinct (basket, item) pairs.")
display(X["transaction"].iloc[:3, :8])
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
for ax, lvl in zip(axes[:2], X):
    s = baskets[lvl].map(len)
    ax.hist(s, bins=range(1, s.max() + 2), align="left", color="#4C72B0")
    ax.set(title=f"Basket size ({lvl} level)", xlabel="distinct items in basket", ylabel="baskets")
freq = X["transaction"].mean().sort_values(ascending=False)
axes[2].barh(freq.index[:20][::-1], freq.values[:20][::-1], color="#55A868")
axes[2].set(title="Top 20 items: share of trips containing them", xlabel="support (transaction level)")
savefig("k3_basket_sizes_item_frequency")
cum = freq.cumsum() / freq.sum()
print("Items needed to cover 50% / 80% of all item occurrences:", int((cum < 0.5).sum()) + 1, "/", int((cum < 0.8).sum()) + 1,
      "of", len(freq))
print("Top 5 items (transaction support):", freq.head(5).round(4).to_dict())
print("Trips with a single item:", int((baskets['transaction'].map(len) == 1).sum()))
""")
code("""
# 3.5 Holdout matrices: discovery year 2014, validation year 2015 (same item columns)
clean_y = {y: clean[clean.Date.dt.year == y] for y in (2014, 2015)}
items_all = X["transaction"].columns
XT = {(lvl, y): one_hot(build_baskets(clean_y[y], lvl), items_all) for lvl in ("transaction", "customer") for y in (2014, 2015)}
display(pd.DataFrame({f"{lvl} {y}": {"baskets": len(m), "mean size": m.sum(axis=1).mean()} for (lvl, y), m in XT.items()}).T.round(2))
print("Customer-level holdout baskets are customer-YEAR baskets (a member's items within one year).")
""")
md("""
**3.6 Structural break check (added after the first run).** The first evaluation showed that the strongest rule's 22 baskets
all fall in 2015. The basket-size and item-frequency distributions are therefore compared by quarter and by year.
""")
code("""
tb = baskets["transaction"]
qtr = tb.index.get_level_values("Date").to_period("Q")
size_q = pd.DataFrame({"trips": tb.groupby(qtr).size(), "mean basket size": tb.map(len).groupby(qtr).mean(),
                       "share of trips with >= 5 items": (tb.map(len) >= 5).groupby(qtr).mean()})
display(size_q.round(3))
year_t = tb.index.get_level_values("Date").year.to_numpy()          # year of every transaction basket (row order of X)
sup_y = pd.DataFrame({y: X["transaction"][year_t == y].mean() for y in (2014, 2015)})
sup_y["ratio 2015/2014"] = sup_y[2015] / sup_y[2014]
common = sup_y[(sup_y[2014] >= 0.01) | (sup_y[2015] >= 0.01)]
print(f"Items with support >= 1% in either year: {len(common)} | ratio 2015/2014: median {common['ratio 2015/2014'].median():.2f}, "
      f"range {common['ratio 2015/2014'].min():.2f}-{common['ratio 2015/2014'].max():.2f}")
display(common.sort_values("ratio 2015/2014", ascending=False).head(8).round(4))
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(common[2014], common[2015], s=14)
for it in common.sort_values("ratio 2015/2014", ascending=False).index[:5]:
    ax.annotate(it, (common.loc[it, 2014], common.loc[it, 2015]), fontsize=8)
lim = [0, common[[2014, 2015]].max().max() * 1.05]
ax.plot(lim, [l * common["ratio 2015/2014"].median() for l in lim], "k:", label="median ratio")
ax.set(xlabel="support 2014", ylabel="support 2015", title="Item support by year (items >= 1%)"); ax.legend()
savefig("k3_structural_break")
""")
obs("transformation")
md("""
**Problems & resolutions.** (1) The mining library needs a Boolean matrix. `one_hot()` builds it directly from the baskets,
and the consistency assertions confirm that no item or basket is lost. (2) Holdout matrices must share the same item
columns, or rule look-ups on 2015 fail for items absent in one year. `one_hot(..., columns=)` enforces this.

**Completion criteria.** ✔ Baskets built at both levels. ✔ One-hot matrices verified against the source lines. ✔ Size and
frequency distributions documented. ✔ Holdout matrices ready.

**Limitations.** Presence/absence only (no quantities). Items are not grouped into categories (e.g. "dairy"), so patterns
between categories are not searched.
""")

# ------------------------------------------------------------------ DATA MINING
md("""
---
## Phase 4: Data Mining
**Purpose.** Choose the mining task and algorithm, set its parameters with evidence, and extract frequent itemsets and
association rules.

**Subtasks.** 4.1 Task and algorithm choice · 4.2 Support-threshold sensitivity · 4.3 Parameter decision · 4.4 Frequent
itemsets · 4.5 Rule generation with support, confidence, lift, leverage and conviction.

**4.1 Task and algorithm.** The task is *association rule mining* (unsupervised, descriptive). **Apriori** (Agrawal &
Srikant, 1994) is used. It finds all itemsets above a minimum support by level-wise search, using the property
that every subset of a frequent itemset is frequent. FP-Growth would return identical itemsets faster, but at this data size
(15k × 167) Apriori runs in seconds. Rules A → C are then scored by:
* support = P(A ∪ C);
* confidence = P(C | A);
* lift = P(C | A) / P(C);
* leverage = P(A ∪ C) − P(A)·P(C);
* conviction = (1 − P(C)) / (1 − confidence).
""")
code("""
# 4.2 How many itemsets/rules does each minimum support produce, and how fast?
rows = []
for lvl, grid in [("transaction", [0.01, 0.005, 0.003, 0.002, 0.0015, 0.001, 0.0007]), ("customer", [0.1, 0.06, 0.04, 0.03, 0.02])]:
    for s in grid:
        t0 = time.time()
        its, rl = mine_rules(X[lvl], s, max_len=3)
        rows.append({"level": lvl, "min_support": s, "min_count": int(np.ceil(s * len(X[lvl]))),
                     "itemsets": len(its), "pairs+": int((its.itemsets.map(len) >= 2).sum()),
                     "rules (lift>1)": len(rl), "max lift": rl.lift.max() if len(rl) else np.nan, "seconds": round(time.time() - t0, 2)})
sens = pd.DataFrame(rows)
display(sens.round(4))
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (lvl, g) in zip(axes, sens.groupby("level", sort=False)):
    ax.plot(g.min_support, g["itemsets"], "o-", label="frequent itemsets"); ax.plot(g.min_support, g["rules (lift>1)"], "s-", label="rules with lift > 1")
    ax.set(xscale="log", title=f"Support-threshold sensitivity ({lvl} level)", xlabel="minimum support (log)", ylabel="count"); ax.legend()
savefig("k4_support_sensitivity")
""")
md("""
**4.3 Parameter decision (fixed before looking at individual rules).**
* *Transaction level:* `min_support = 0.001`, i.e. at least **15 trips** (criterion 1). Higher thresholds leave almost
  no pairs (at 0.005 only common-item pairs survive), lower ones admit itemsets seen in fewer than 15 trips. Minimum
  confidence is **not** imposed: with 2.5 items per trip, confidences are inevitably low, and lift and the null model judge interest.
* *Customer level:* `min_support = 0.02` (at least 78 customers) and `min_confidence = 0.3`. Customer baskets are
  about 9 items, so supports are much higher; the confidence filter keeps the rule list readable.
* `max_len = 3` at both levels (rules with at most two antecedent items, which is what a placement or recommendation can use).
""")
code("""
PARAMS = {"transaction": {"min_support": 0.001, "min_confidence": 0.0, "max_len": 3},
          "customer": {"min_support": 0.02, "min_confidence": 0.3, "max_len": 3}}
itemsets, rules = {}, {}
for lvl, prm in PARAMS.items():
    itemsets[lvl], rules[lvl] = mine_rules(X[lvl], **prm)
    print(f"{lvl:11s}: {len(itemsets[lvl])} frequent itemsets (sizes {itemsets[lvl].itemsets.map(len).value_counts().sort_index().to_dict()}), "
          f"{len(rules[lvl])} rules with lift > 1")
    assert (rules[lvl]["count"] >= np.ceil(prm["min_support"] * len(X[lvl])) - 1e-9).all()
cols = ["rule", "support", "count", "confidence", "lift", "leverage", "conviction"]
print("Transaction level, top 10 rules by lift:"); display(rules["transaction"][cols].head(10).round(4))
print("Transaction level, top 10 rules by confidence:"); display(rules["transaction"].sort_values("confidence", ascending=False)[cols].head(10).round(4))
print("Customer level, top 10 rules by lift:"); display(rules["customer"][cols].head(10).round(4))
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, lvl in zip(axes, rules):
    r = rules[lvl]
    sc = ax.scatter(r.support, r.confidence, c=r.lift, cmap="viridis", s=18 + 30 * (r.antecedents.map(len) - 1), alpha=0.8)
    plt.colorbar(sc, ax=ax, label="lift"); ax.set(xscale="log", title=f"{lvl} rules: support vs confidence (colour = lift)",
                                                   xlabel="support (log)", ylabel="confidence")
savefig("k4_rules_support_confidence_lift")

top = freq.index[:15]
Xt = X["transaction"][top].to_numpy().astype(float)
co = Xt.T @ Xt / len(Xt); p = np.diag(co)
lift_m = pd.DataFrame(co / np.outer(p, p), index=top, columns=top)
np.fill_diagonal(lift_m.values, np.nan)
plt.figure(figsize=(10, 8)); sns.heatmap(lift_m, cmap="RdBu_r", center=1, annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Pairwise lift between the 15 most frequent items (transaction level)")
savefig("k4_top_items_lift_heatmap")
print("Share of top-15 pairs with lift < 1:", round(float((lift_m.values[~np.isnan(lift_m.values)] < 1).mean()), 3))
""")
obs("mining")
md("""
**Problems & resolutions.** (1) At the transaction level, standard thresholds from textbook examples (support ≥ 1%,
confidence ≥ 50%) return **no rules at all**: no pair reaches 1% support with lift > 1, and the maximum confidence is far
below 50%. Instead of lowering thresholds until "interesting" rules appear, the threshold was tied to a minimum
count (15 trips) and validity is left to the evaluation phase. (2) Popular items (whole milk, vegetables, rolls) dominate
*confidence* rankings simply because they are common. Lift and leverage correct for this, so rules are ranked by lift.

**Completion criteria.** ✔ Task and algorithm justified. ✔ Thresholds chosen from a sensitivity analysis and a pre-declared
minimum count. ✔ Frequent itemsets and rules extracted at both levels with five interest measures.

**Limitations.** `max_len = 3` excludes longer patterns (rare at 2.5 items per trip). Thresholds are a design choice: the
sensitivity table shows how the rule set grows as they are lowered.
""")

# ------------------------------------------------------------------ INTERPRETATION / EVALUATION
md("""
---
## Phase 5: Interpretation / Evaluation
**Purpose.** Decide which mined patterns are *valid, stable and useful knowledge*, and translate them into business terms.

**Subtasks.** 5.1 Descriptive quality of the rule sets · 5.2 Statistical validity (two null models, FDR) · 5.3 Temporal
stability (2014 → 2015) · 5.4 Redundancy · 5.5 Criteria verdict · 5.6 Interpretation and business recommendations.
""")
code("""
# 5.1 What do the rules look like overall?
for lvl, r in rules.items():
    print(f"{lvl:11s}: {len(r)} rules | lift median {r.lift.median():.3f}, max {r.lift.max():.3f} | "
          f"confidence median {r.confidence.median():.3f}, max {r.confidence.max():.3f} | "
          f"leverage max {r.leverage.max():.4f}")
    print("   most frequent consequents:", r.consequents.map(lambda c: ", ".join(sorted(c))).value_counts().head(5).to_dict())
""")
md("""
**5.2 Statistical validity.** A lift above 1 can arise by chance, especially for itemsets seen in only 15–30 baskets,
and several hundred rules are examined at once. Two tests are compared:

* **Fisher's exact test** (one-sided), treating baskets as exchangeable draws. This is the textbook test (e.g. Webb, 2007), but it
  assumes every basket is equally likely to contain any item.
* **Curveball null model** (Strona et al., 2014; Gionis et al., 2007 for the swap idea). The basket × item matrix is
  randomised while keeping **every basket's size and every item's frequency exactly**. A rule is valid only if its itemset
  occurs more often than in such randomised data. This matters when basket sizes vary: large baskets contain many items
  "by size alone". The Monte Carlo p-value is (1 + #{null ≥ observed}) / (B + 1), with B = 1,999 randomisations (499 for the pooled comparison).
  At **transaction level the randomisation is done within each year** (2014 and 2015 separately), so the null also keeps
  each item's frequency per year (see 3.6). The pooled version is shown for comparison. Customer baskets span both years
  and cannot be stratified this way. The **year-adjusted lift** = observed count / Σ_year n_y·supp_y(A)·supp_y(C) shows the
  same correction descriptively.

Both use Benjamini–Hochberg FDR control at 5% across all rules of a level.

**Resolution problem (found while evaluating the first run).** A Monte Carlo p-value cannot be smaller than
1/(B+1). In the first run (B = 499, floor 0.002) and with 240 rules, BH needs a smallest p below 0.05/240 ≈ 0.0002 unless many
rules tie at the floor, so "no rule survives FDR" would be an artefact of B, not evidence. B is now 1,999 (floor 0.0005); resolving
every rule exactly would need B ≈ 10⁴–10⁵ (hours). Instead criterion 3 uses a
**tail p-value extrapolated from the same randomisations**: the more conservative of a normal tail (null mean and SD,
continuity-corrected) and a Poisson tail with the null mean. The Monte Carlo p-values (B = 1,999, same year-stratified
randomisations, same BH correction) are kept as a check: where they are resolvable the two must agree (checked below), and the
verdict is reported under both. A Monte Carlo test cannot reject below its floor of 1/2,000, so its failure to reject is
*consistent with* the verdict but does not confirm a null. The agreement check below is done in two ranges: the resolvable
range (0.02 < p_MC < 0.5) and the **decisive range** (p_MC ≤ 0.01), where BH decisions are made.
""")
code("""
N_NULL = 1999          # randomisations for the decisive tests (about 20 min on the test machine); 499 gives a quick run
N_NULL_POOLED = 499    # pooled comparison only
t0 = time.time()
for lvl, r in rules.items():
    r["p_fisher"] = fisher_pvalues(r, X[lvl]); r["q_fisher"] = bh_fdr(r["p_fisher"])
    # transaction level: randomise within year (3.6); customer baskets span both years and cannot be stratified
    nt = null_model_test(r, X[lvl], n_null=N_NULL, seed=RANDOM_STATE, strata=year_t if lvl == "transaction" else None)
    for c in ["null_mean", "null_sd", "null_adjusted_lift", "p_null", "q_null", "p_null_tail", "q_null_tail", "p_null_normal"]:
        r[c] = nt[c]
    r["q_null_normal"] = bh_fdr(r["p_null_normal"])
# For comparison only: the pooled (unstratified) null at transaction level, as used in the first run
rt = rules["transaction"]
pooled = null_model_test(rt, X["transaction"], n_null=N_NULL_POOLED, seed=RANDOM_STATE)
rt["q_null_tail_pooled"] = pooled["q_null_tail"]; rt["null_mean_pooled"] = pooled["null_mean"]
rt["lift_year_adjusted"] = stratified_lift(rt, X["transaction"], year_t)
print(f"Null-model randomisations done in {time.time() - t0:.0f} s")
val = pd.DataFrame({lvl: {"rules tested": len(r),
                          "Fisher p < 0.05": int((r.p_fisher < 0.05).sum()), "Fisher q < 0.05 (FDR)": int((r.q_fisher < 0.05).sum()),
                          "null model, Monte Carlo p < 0.05": int((r.p_null < 0.05).sum()),
                          "null model, Monte Carlo q < 0.05 (FDR)": int((r.q_null < 0.05).sum()),
                          "null model, tail p < 0.05": int((r.p_null_tail < 0.05).sum()),
                          "null model, tail q < 0.05 (FDR)  [criterion 3]": int((r.q_null_tail < 0.05).sum()),
                          "sensitivity: normal tail alone, q < 0.05": int((r.q_null_normal < 0.05).sum()),
                          "smallest tail q": float(r.q_null_tail.min()),
                          "smallest possible Monte Carlo p": 1 / (N_NULL + 1),
                          "pooled null (not year-stratified), tail q < 0.05": int((r.q_null_tail_pooled < 0.05).sum()) if "q_null_tail_pooled" in r else np.nan,
                          "year-adjusted lift > 1": int((r.lift_year_adjusted > 1).sum()) if "lift_year_adjusted" in r else np.nan,
                          "median expected count: independence": float((r["antecedent support"] * r["consequent support"] * len(X[lvl])).median()),
                          "median expected count: null model": float(r.null_mean.median()),
                          "median observed count": float(r["count"].median())} for lvl, r in rules.items()})
display(val.round(4))
# Check of the tail approximation against the Monte Carlo p-values where those are resolvable (0.02 < p < 0.5)
chk = {}
for lvl, r in rules.items():
    ok = (r.p_null > 0.02) & (r.p_null < 0.5)
    chk[lvl] = {"rules in resolvable range": int(ok.sum()),
                "corr(log p_MC, log p_tail)": np.corrcoef(np.log(r.p_null[ok]), np.log(r.p_null_tail[ok]))[0, 1],
                "median p_tail / p_MC": float((r.p_null_tail[ok] / r.p_null[ok]).median()),
                "share p_tail >= p_MC (conservative)": float((r.p_null_tail[ok] >= r.p_null[ok]).mean()),
                "null variance / mean (median)": float((r.null_sd ** 2 / r.null_mean).median())}
display(pd.DataFrame(chk).round(3))
# Agreement in the decisive range (p_MC <= 0.01), and the same verdicts with BH over unique itemsets (A->C and C->A share one test)
dec = {}
for lvl, r in rules.items():
    d = r.p_null <= 0.01
    iset = pd.Series(["|".join(sorted(a | c)) for a, c in zip(r.antecedents, r.consequents)], index=r.index)
    u = r[~iset.duplicated()]
    dec[lvl] = {"rules with p_MC <= 0.01": int(d.sum()),
                "rules at the Monte Carlo floor": int((r.p_null <= 1.5 / (N_NULL + 1)).sum()),
                "median p_tail / p_MC (decisive range)": float((r.p_null_tail[d] / r.p_null[d]).median()),
                "median p_normal / p_MC (decisive range)": float((r.p_null_normal[d] / r.p_null[d]).median()),
                "smallest Monte Carlo q": float(r.q_null.min()),
                "unique itemsets tested": len(u),
                "itemset-level BH: smallest tail q": float(bh_fdr(u.p_null_tail).min()),
                "itemset-level BH: smallest Monte Carlo q": float(bh_fdr(u.p_null).min())}
display(pd.DataFrame(dec).round(4))
# Customer level: rules that only the normal tail (which tracks the Monte Carlo p there) would pass. Exploratory only.
rc = rules["customer"]
expl = rc[rc.q_null_normal < 0.05].copy()
expl["lift_2014"] = rule_metrics_on(expl, XT[("customer", 2014)])["lift"].to_numpy()
expl["lift_2015"] = rule_metrics_on(expl, XT[("customer", 2015)])["lift"].to_numpy()
expl["both_years"] = (expl.lift_2014 > 1) & (expl.lift_2015 > 1)
print(f"Customer rules with normal-tail q < 0.05: {len(expl)} ({int(expl.both_years.sum())} also with lift > 1 in both years). Exploratory only:")
display(expl[["rule", "count", "lift", "p_null", "q_null", "q_null_normal", "q_null_tail", "lift_2014", "lift_2015", "both_years"]].round(4))
""")
code("""
for lvl, r in rules.items():
    print(f"{lvl}: rules with the smallest null-model p-values")
    display(r.sort_values(["p_null_tail", "null_adjusted_lift"], ascending=[True, False])
             [["rule", "count", "lift", "null_mean", "null_sd", "null_adjusted_lift", "p_null", "p_null_tail", "q_null_tail", "q_fisher"]].head(10).round(4))
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, lvl in zip(axes, rules):
    r = rules[lvl]
    exp_ind = r["antecedent support"] * r["consequent support"] * len(X[lvl])
    ax.scatter(exp_ind, r["count"], s=12, alpha=0.6, label="expected under independence")
    ax.scatter(r.null_mean, r["count"], s=12, alpha=0.6, label="expected under null model (sizes kept)")
    lim = [0, max(r["count"].max(), r.null_mean.max()) * 1.05]
    ax.plot(lim, lim, "k:"); ax.set(xlim=lim, ylim=lim, title=f"{lvl}: observed vs expected itemset counts",
                                   xlabel="expected count", ylabel="observed count"); ax.legend(fontsize=8)
savefig("k5_observed_vs_expected")
""")
md("""
**5.3 Temporal stability.** Rules are mined on 2014 with the same parameters and re-measured on 2015.
A *stable* rule keeps lift > 1 in 2015. As a rough heuristic, if 2014 lifts were pure noise about half of the rules would stay above 1 and
the two years' lifts would be uncorrelated (regression to the mean). This ignores that under the size-preserving null many pairs have
expected lift below 1, so it is only a reference point. With 7,981 trips in 2014, support 0.001 means at least 8 trips, which is
below the 15-basket floor of criterion 1, so the 2014-only rules are a looser candidate set.
""")
code("""
stab = {}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, lvl in zip(axes, PARAMS):
    _, r14 = mine_rules(XT[(lvl, 2014)], **PARAMS[lvl])
    m15 = rule_metrics_on(r14, XT[(lvl, 2015)])
    r14 = r14.assign(lift_2015=m15["lift"].to_numpy(), count_2015=m15["count"].to_numpy())
    rho = r14[["lift", "lift_2015"]].corr("spearman").iloc[0, 1]
    stab[lvl] = {"rules mined on 2014": len(r14), "lift > 1 in 2015": int((r14.lift_2015 > 1).sum()),
                 "share lift > 1 in 2015": (r14.lift_2015 > 1).mean(), "Spearman rho(lift 2014, lift 2015)": rho,
                 "median lift 2014": r14.lift.median(), "median lift 2015": r14.lift_2015.median()}
    ax.scatter(r14.lift, r14.lift_2015, s=12, alpha=0.6); ax.axhline(1, color="k", ls=":"); ax.axvline(1, color="k", ls=":")
    ax.set(title=f"{lvl}: lift of 2014 rules, re-measured in 2015 (rho {rho:.2f})", xlabel="lift 2014", ylabel="lift 2015")
    # attach to the full-period rules: does the same rule (by itemsets) replicate?
    key14 = dict(zip(zip(r14.antecedents, r14.consequents), r14.lift_2015))
    rules[lvl]["lift_2015_holdout"] = [key14.get((a, c), np.nan) for a, c in zip(rules[lvl].antecedents, rules[lvl].consequents)]
    # direct year-by-year lifts for every full-period rule (also for rules not frequent in 2014)
    rules[lvl]["lift_2014"] = rule_metrics_on(rules[lvl], XT[(lvl, 2014)])["lift"].to_numpy()
    rules[lvl]["lift_2015"] = rule_metrics_on(rules[lvl], XT[(lvl, 2015)])["lift"].to_numpy()
savefig("k5_temporal_stability")
display(pd.DataFrame(stab).round(3))
""")
code("""
# 5.4 Redundancy: drop rules whose antecedent can be shortened without losing confidence
for lvl, r in rules.items():
    pr = prune_redundant(r)
    r["non_redundant"] = r.index.isin(pr.index)
    print(f"{lvl}: {len(r)} rules -> {len(pr)} non-redundant")

# 5.5 Criteria verdict per rule: candidate (1-2) -> validated (3-4)
for lvl, r in rules.items():
    r["c3_valid"] = r.q_null_tail < 0.05
    r["c4_stable"] = (r.lift_2014 > 1) & (r.lift_2015 > 1)
    r["validated"] = r.c3_valid & r.c4_stable
verdict = pd.DataFrame({lvl: {"candidates (support + lift > 1)": len(r), "criterion 3: null model FDR 5%": int(r.c3_valid.sum()),
                              "criterion 4: lift > 1 in both years": int(r.c4_stable.sum()),
                              "validated (3 and 4)": int(r.validated.sum()),
                              "validated and non-redundant": int((r.validated & r.non_redundant).sum())} for lvl, r in rules.items()})
display(verdict)
for lvl, r in rules.items():
    v = r[r.validated & r.non_redundant]
    print(f"{lvl}: validated, non-redundant rules (by null-adjusted lift)")
    display(v.sort_values("null_adjusted_lift", ascending=False)
             .reindex(columns=["rule", "count", "support", "confidence", "lift", "lift_year_adjusted", "null_adjusted_lift", "q_null_tail", "lift_2014", "lift_2015"]).head(15).round(4))
""")
code("""
# Criterion 4 for the strongest transaction candidates by lift, whatever their criterion-3 result:
r = rules["transaction"]
display(r.sort_values("lift", ascending=False)[["rule", "count", "lift", "lift_year_adjusted", "lift_2014", "lift_2015", "q_null_tail_pooled", "q_null_tail"]].head(12).round(3))
print("Transaction rules with lift > 1 in both years:", int(r.c4_stable.sum()), "of", len(r),
      "| expected if each year's lift were a coin flip around 1: about", round(len(r) / 4))
""")
obs("evaluation")
md("""
**Problems & resolutions.**
1. *Naive significance overstates the customer-level rules.* Fisher's test treats baskets as exchangeable, but customer
   baskets range from 1 to 26 distinct items. The null model that keeps sizes shows how much co-occurrence is explained by
   basket size alone (the "observed vs expected" figure), and that becomes the validity criterion.
2. *Multiple testing.* Hundreds of rules are tested per level, so p < 0.05 alone would yield many false discoveries.
   Benjamini–Hochberg controls the expected false-discovery share.
3. *Resolution of the permutation test.* The first run used the Monte Carlo p-value for criterion 3 and found **no** rule
   passing at either level. With B = 499 the smallest attainable p is 0.002, and BH over 240–790 rules then makes q < 0.05
   practically unreachable (it would need about ten rules tied at the floor). Criterion 3 now uses the tail p-value extrapolated
   from the null mean and SD (B = 1,999). *Calibration (decisive-range table above):* at transaction level the tail p ≈ the
   Monte Carlo p, and the normal tail is anti-conservative. At **customer level** the null variance is well below the mean, so the
   Poisson part makes the tail p about 3× too large, and there the normal tail tracks the Monte Carlo p. Under the normal tail
   15 customer rules (7 itemsets) would pass. The amended decision statistic (the conservative tail p, fixed at amendment (a) before the normal-tail comparison) is kept, but the **customer-level verdict is
   inconclusive rather than negative**: those rules are listed as exploratory. Customer baskets cannot be year-stratified, and
   most of them involve sausage (×4.6 in 2015), so a year effect is a plausible alternative explanation.
4. *Dependent tests.* Rules sharing an itemset (A → C, C → A, and the three rules of a 3-itemset) have the same count and
   therefore the same p-value, and overlapping itemsets are positively dependent. BH remains valid under positive regression
   dependence (Benjamini & Yekutieli, 2001), and identical p-values do not inflate the false-discovery share.
5. *Symmetric rules.* A → C and C → A share the same itemset and therefore the same p-value and lift; they are counted
   separately in the tables but are one association.
6. *Structural break between years (found after the first run).* Mean basket size jumps from about 2.26 in every 2014 quarter to
   about 2.86 in every 2015 quarter, and several items' frequencies change by factors of 2–7.5 at the year boundary (3.6). A pooled
   null model then counts "both items more frequent in 2015" as association. Resolution: the transaction-level null model is
   randomised within year, a year-adjusted lift is reported, and the pooled result is kept for comparison. The cause of the break
   (data collection, a change at the store, or how the published dataset was assembled) cannot be determined from the data.

**Completion criteria.** ✔ Rule quality described. ✔ Validity tested against two null models with FDR control. ✔ Temporal
replication measured. ✔ Redundancy removed. ✔ Pre-declared criteria applied to every rule. ✔ Interpretation below is
graded by this evidence.

**Limitations.** Associations are not causal (a promotion on one item will not necessarily lift the other). The curveball null
preserves sizes and frequencies but not other structure (e.g. customers' habits across trips). Its mixing
(5 trades per basket per randomisation) was not diagnosed separately, and the pooled comparison uses B = 499. Two years is a short window
for stability. There are no prices, so "usefulness" cannot be measured in revenue.
""")
md("### 5.6 Interpretation and business recommendations")
obs("recommendations", "Interpretation and recommendations")

# ------------------------------------------------------------------ USING THE KNOWLEDGE
md("""
---
## Using the discovered knowledge (KDD: consolidation)
The rule sets with all evaluation columns are exported so that they can be explored without re-running the mining:
`models/rules_transaction.csv`, `models/rules_customer.csv` and `models/rules_metadata.json`. The Streamlit app
`app/rule_explorer.py` reads these files to filter rules by item and metric, flag validated rules, and suggest items for a
basket. It is not deployed publicly.
""")
code("""
export_cols = ["rule", "antecedents", "consequents", "antecedent support", "consequent support", "support", "count",
               "confidence", "lift", "leverage", "conviction", "p_fisher", "q_fisher", "null_mean", "null_sd", "null_adjusted_lift",
               "p_null", "q_null", "p_null_tail", "q_null_tail", "p_null_normal", "q_null_normal", "q_null_tail_pooled", "lift_year_adjusted", "lift_2014", "lift_2015", "non_redundant", "c3_valid", "c4_stable", "validated"]
for lvl, r in rules.items():
    rules_to_frame(r.reindex(columns=export_cols)).to_csv(MODEL_DIR / f"rules_{lvl}.csv", index=False)
meta = {"params": PARAMS, "n_null": N_NULL, "baskets": {lvl: len(X[lvl]) for lvl in X}, "items": int(X["transaction"].shape[1]),
        "preprocessing": prep_report, "criteria": ["count >= 15 baskets", "lift > 1", "curveball null tail q < 0.05 (BH); transaction level randomised within year",
                                                   "lift > 1 in 2014 and in 2015"],
        "validated_rules": {lvl: int(r.validated.sum()) for lvl, r in rules.items()},
        "item_support_transaction": freq.round(5).to_dict(),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "mlxtend": mlxtend.__version__},
        "created": time.strftime("%Y-%m-%d")}
(MODEL_DIR / "rules_metadata.json").write_text(json.dumps(meta, indent=2))
back = rules_from_csv(MODEL_DIR / "rules_transaction.csv")
assert len(back) == len(rules["transaction"]) and (back.antecedents.values == rules["transaction"].antecedents.values).all()
print("Exported:", [p.name for p in sorted(MODEL_DIR.glob("rules_*"))], "| reload check passed")
print("Example recommendation for a basket {sausage, yogurt}:")
display(recommend(["sausage", "yogurt"], rules["transaction"]).round(3))
""")

md("---\n## Findings")
obs("findings", "Findings")
md("""
## Limitations
* Member + date approximates a transaction; there are no quantities, prices, store or time-of-day attributes.
* A single retailer over two years; the data's provenance is not documented by the Kaggle publisher.
* Associations are correlational. Their business effect (e.g. of placing items together) needs an experiment (A/B test).
* The null model controls basket size and item popularity, but not all dependence (e.g. repeated habits of the same customer
  across trips at the transaction level).
* Item labels are not grouped into categories; category-level patterns may be stronger and are not explored.

## Conclusion
""")
obs("conclusion", "Conclusion")
md("""
## References
1. Fayyad, U., Piatetsky-Shapiro, G., & Smyth, P. (1996). From data mining to knowledge discovery in databases. *AI Magazine*, 17(3), 37–54.
2. Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. *Proc. VLDB*, 487–499.
3. Brin, S., Motwani, R., Ullman, J. D., & Tsur, S. (1997). Dynamic itemset counting and implication rules for market basket data (conviction). *Proc. SIGMOD*.
4. Webb, G. I. (2007). Discovering significant patterns. *Machine Learning*, 68(1), 1–33.
5. Gionis, A., Mannila, H., Mielikäinen, T., & Tsaparas, P. (2007). Assessing data mining results via swap randomization. *ACM TKDD*, 1(3).
6. Strona, G., Nappo, D., Boccacci, F., Fattorini, S., & San-Miguel-Ayanz, J. (2014). A fast and unbiased procedure to randomize ecological binary matrices with fixed row and column totals. *Nature Communications*, 5, 4114.
7. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *J. R. Stat. Soc. B*, 57(1), 289–300.
   Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Ann. Statist.*, 29(4), 1165–1188.
8. Raschka, S. (2018). MLxtend: Providing machine learning and data science utilities. *JOSS*, 3(24), 638.
9. Groceries dataset (Kaggle, `heeraldedhia/groceries-dataset`).
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = HERE / "03_KDD_Groceries.ipynb"; nbf.write(nb, out)
print("Wrote", out, "with", len(cells), "cells")
