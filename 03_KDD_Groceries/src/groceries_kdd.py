"""Reusable functions for the KDD Groceries association-rule project.

Single source of truth: the notebook embeds an exact copy of this file (inserted by
``notebooks/build_notebook.py``); the rule-explorer app and the tests import it.
"""
from pathlib import Path
import os
import shutil
import subprocess
import urllib.request

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from scipy.stats import fisher_exact

DATA_FILE = "Groceries_dataset.csv"
KAGGLE_DATASET = "heeraldedhia/groceries-dataset"
# Public mirror with identical content (38,765 rows; verified against the Kaggle file)
PUBLIC_URL = "https://raw.githubusercontent.com/mrnirmdhni/Groceries_dataset/main/Groceries_dataset.csv"
REQUIRED_COLUMNS = ["Member_number", "Date", "itemDescription"]
DATE_FORMAT = "%d-%m-%Y"
LEVEL_KEYS = {"transaction": ["Member_number", "Date"], "customer": ["Member_number"]}


# ---------------------------------------------------------------- Selection
def get_data(data_dir="data"):
    """Return the path of the raw CSV: local file -> Kaggle API -> public mirror."""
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
            if target.exists():
                return target
        except Exception as exc:
            print("Kaggle download failed, using the public mirror:", exc)
    urllib.request.urlretrieve(PUBLIC_URL, target)
    return target


def load_raw(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[REQUIRED_COLUMNS]


# ---------------------------------------------------------------- Preprocessing
def preprocess(df):
    """Clean the transaction lines. Returns (clean_df, report).

    * strip whitespace and lower-case item names (e.g. 'UHT-milk' -> 'uht-milk')
    * parse dates (dd-mm-yyyy); rows with unparseable dates, missing member or item are dropped
    * exact duplicate lines (same member, date, item) are dropped: the data has no quantity column,
      so a repeated line adds no information to a presence/absence basket
    """
    report = {"rows_in": len(df)}
    out = df.copy()
    out["itemDescription"] = out["itemDescription"].astype("string").str.strip().str.lower()
    out["Member_number"] = pd.to_numeric(out["Member_number"], errors="coerce")
    out["Date"] = pd.to_datetime(out["Date"], format=DATE_FORMAT, errors="coerce")
    bad = out[REQUIRED_COLUMNS].isna().any(axis=1) | (out["itemDescription"] == "")
    report["rows_missing_or_invalid"] = int(bad.sum())
    out = out[~bad]
    dup = out.duplicated(REQUIRED_COLUMNS)
    report["duplicate_lines_removed"] = int(dup.sum())
    out = out[~dup].copy()
    out["Member_number"] = out["Member_number"].astype(int)
    report["rows_out"] = len(out)
    return out.reset_index(drop=True), report


# ---------------------------------------------------------------- Transformation
def build_baskets(df, level="transaction"):
    """Group lines into baskets: 'transaction' = member + date, 'customer' = member (whole period).

    Returns a Series of sorted item lists indexed by the basket key.
    """
    if level not in LEVEL_KEYS:
        raise ValueError(f"level must be one of {list(LEVEL_KEYS)}")
    return df.groupby(LEVEL_KEYS[level])["itemDescription"].agg(lambda s: sorted(set(s)))


def one_hot(baskets, columns=None):
    """Boolean basket x item matrix. `columns` fixes the item order (missing items -> all False)."""
    items = sorted({i for b in baskets for i in b}) if columns is None else list(columns)
    pos = {item: j for j, item in enumerate(items)}
    m = np.zeros((len(baskets), len(items)), dtype=bool)
    for r, basket in enumerate(baskets):
        for item in basket:
            if item in pos:
                m[r, pos[item]] = True
    return pd.DataFrame(m, columns=items)


# ---------------------------------------------------------------- Data mining
def mine_rules(onehot, min_support, min_confidence=0.0, min_lift=1.0, max_len=3):
    """Apriori frequent itemsets + association rules with support, confidence, lift, leverage, conviction."""
    itemsets = apriori(onehot, min_support=min_support, use_colnames=True, max_len=max_len)
    cols = ["rule", "antecedents", "consequents", "antecedent support", "consequent support", "support", "count",
            "confidence", "lift", "leverage", "conviction"]
    if itemsets.empty or (itemsets["itemsets"].map(len) < 2).all():
        return itemsets, pd.DataFrame(columns=cols)
    rules = association_rules(itemsets, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence].copy()
    if rules.empty:
        return itemsets, pd.DataFrame(columns=cols)
    rules["count"] = (rules["support"] * len(onehot)).round().astype(int)
    rules["rule"] = rules.apply(lambda r: f"{{{', '.join(sorted(r.antecedents))}}} -> {{{', '.join(sorted(r.consequents))}}}", axis=1)
    return itemsets, rules[cols].sort_values("lift", ascending=False).reset_index(drop=True)


def rule_metrics_on(rules, onehot):
    """Re-compute support, confidence and lift of given rules on another basket matrix (e.g. a holdout year)."""
    n, rows = len(onehot), []
    for a, c in zip(rules["antecedents"], rules["consequents"]):
        A = onehot.reindex(columns=sorted(a), fill_value=False).all(axis=1)
        C = onehot.reindex(columns=sorted(c), fill_value=False).all(axis=1)
        sup_a, sup_c, sup_ac = A.mean(), C.mean(), (A & C).mean()
        rows.append({"support": sup_ac, "count": int((A & C).sum()),
                     "confidence": sup_ac / sup_a if sup_a else np.nan,
                     "lift": sup_ac / (sup_a * sup_c) if sup_a and sup_c else np.nan})
    return pd.DataFrame(rows, index=rules.index)


# ---------------------------------------------------------------- Interpretation / evaluation
def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.empty(n)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(q, 1.0)


def fisher_pvalues(rules, onehot):
    """One-sided Fisher exact test of A and C co-occurring more than expected, treating baskets as exchangeable."""
    out = []
    for a, c in zip(rules["antecedents"], rules["consequents"]):
        A = onehot[sorted(a)].all(axis=1).to_numpy()
        C = onehot[sorted(c)].all(axis=1).to_numpy()
        table = [[(A & C).sum(), (A & ~C).sum()], [(~A & C).sum(), (~A & ~C).sum()]]
        out.append(fisher_exact(table, alternative="greater")[1])
    return np.array(out)


def curveball(matrix, rng, n_trades=None):
    """Random binary matrix with exactly the same row sums (basket sizes) and column sums (item frequencies).

    Curveball algorithm (Strona et al., 2014): repeatedly pick two baskets and randomly re-deal the items
    that only one of them contains. Default: 5 trades per basket.
    """
    m = np.asarray(matrix, dtype=bool)
    rows = [set(np.flatnonzero(r)) for r in m]
    n = len(rows)
    for i, j in rng.integers(0, n, size=(n_trades or 5 * n, 2)):
        if i == j:
            continue
        a, b = rows[i], rows[j]
        only_a, only_b = a - b, b - a
        if not only_a or not only_b:
            continue
        pool = list(only_a | only_b)
        rng.shuffle(pool)
        shared, k = a & b, len(only_a)
        rows[i], rows[j] = shared | set(pool[:k]), shared | set(pool[k:])
    out = np.zeros_like(m)
    for r, s in enumerate(rows):
        out[r, list(s)] = True
    return out


def _itemset_counts(m, sets):
    """Number of baskets containing each itemset (pairs via one matrix product, larger sets directly)."""
    mf = m.astype(np.float32)                     # float matrix product uses BLAS (fast); counts are exact integers
    co = np.rint(mf.T @ mf).astype(int)
    return np.array([co[s[0], s[1]] if len(s) == 2 else m[:, list(s)].all(axis=1).sum() for s in sets])


def null_model_test(rules, onehot, n_null=199, seed=42, strata=None):
    """Compare each rule's itemset count with its distribution under the curveball null model.

    Returns a DataFrame with null_mean, null_sd, null-adjusted lift (observed / null mean),
    the Monte Carlo p-value p_null = (1 + #null >= observed) / (n_null + 1) with its BH q-value q_null, and a
    tail p-value p_null_tail with BH q-value q_null_tail.

    p_null cannot fall below 1 / (n_null + 1), so with hundreds of rules BH can never reach q < 0.05 unless many
    rules tie at that floor: the Monte Carlo p-values are resolution-limited. p_null_tail extrapolates the tail
    from the null distribution's moments and takes the MORE conservative of two approximations: a normal tail with
    the null mean and SD (continuity-corrected) and a Poisson(null mean) tail (wider whenever the null variance is
    below its mean, which is typical here).

    strata (optional, one label per basket, e.g. the year): randomise within each stratum separately, so the null
    also keeps every item's frequency *per stratum*. Needed when item frequencies shift between strata, otherwise two
    items that both became more common in one period look associated in the pooled data.
    """
    from scipy.stats import norm, poisson
    m = onehot.to_numpy()
    col = {c: j for j, c in enumerate(onehot.columns)}
    sets = sorted({tuple(sorted(col[i] for i in a | c)) for a, c in zip(rules["antecedents"], rules["consequents"])})
    observed = _itemset_counts(m, sets)
    rng = np.random.default_rng(seed)
    blocks = [np.arange(len(m))] if strata is None else \
        [np.flatnonzero(np.asarray(strata) == v) for v in pd.unique(np.asarray(strata))]
    null = np.empty((n_null, len(sets)))
    for b in range(n_null):
        rand = np.empty_like(m, dtype=bool)
        for idx in blocks:
            rand[idx] = curveball(m[idx], rng)
        null[b] = _itemset_counts(rand, sets)
    stats = pd.DataFrame({"null_mean": null.mean(0), "null_sd": null.std(0, ddof=1),
                          "p_null": (1 + (null >= observed).sum(0)) / (n_null + 1)})
    where = {s: k for k, s in enumerate(sets)}
    keys = [where[tuple(sorted(col[i] for i in a | c))] for a, c in zip(rules["antecedents"], rules["consequents"])]
    res = stats.iloc[keys].reset_index(drop=True)
    res.index = rules.index
    res["observed"] = rules["count"].to_numpy()
    res["null_adjusted_lift"] = res["observed"] / res["null_mean"]
    res["q_null"] = bh_fdr(res["p_null"])
    sd = res["null_sd"].clip(lower=1e-9)
    p_norm = norm.sf((res["observed"] - 0.5 - res["null_mean"]) / sd)
    p_pois = poisson.sf(res["observed"] - 1, res["null_mean"])
    res["p_null_normal"] = p_norm                  # sensitivity: normal tail alone
    res["p_null_tail"] = np.maximum(p_norm, p_pois)
    res["q_null_tail"] = bh_fdr(res["p_null_tail"])
    return res


def stratified_lift(rules, onehot, strata):
    """Lift against a stratum-adjusted expectation: observed count / sum over strata of n_s * supp_s(A) * supp_s(C).

    Equals ordinary lift when there is one stratum. Removes the part of a pooled lift that only reflects both items
    being more frequent in the same stratum (e.g. year).
    """
    strata = np.asarray(strata)
    expected = np.zeros(len(rules))
    for v in pd.unique(strata):
        sub = onehot[strata == v]
        for k, (a, c) in enumerate(zip(rules["antecedents"], rules["consequents"])):
            A = sub.reindex(columns=sorted(a), fill_value=False).all(axis=1).mean()
            C = sub.reindex(columns=sorted(c), fill_value=False).all(axis=1).mean()
            expected[k] += len(sub) * A * C
    observed = rules["count"].to_numpy()
    return pd.Series(observed / expected, index=rules.index)


def prune_redundant(rules):
    """Drop a rule if a rule with the same consequent and a strict subset of its antecedent has >= confidence."""
    keep = []
    for idx, r in rules.iterrows():
        simpler = rules[(rules["consequents"] == r["consequents"]) &
                        rules["antecedents"].map(lambda a: a < r["antecedents"])]
        keep.append(not (simpler["confidence"] >= r["confidence"]).any())
    return rules[np.array(keep, dtype=bool)]


# ---------------------------------------------------------------- Using the knowledge (app)
def recommend(basket, rules, top_k=5, metric="lift"):
    """Items suggested for a basket: consequents of rules whose antecedent is contained in the basket."""
    basket = {str(i).strip().lower() for i in basket}
    hits = rules[rules["antecedents"].map(lambda a: set(a) <= basket) &
                 rules["consequents"].map(lambda c: not set(c) & basket)]
    if hits.empty:
        return pd.DataFrame(columns=["item", "because_of", "confidence", "lift"])
    rows = [{"item": ", ".join(sorted(r.consequents)), "because_of": ", ".join(sorted(r.antecedents)),
             "confidence": r.confidence, "lift": r.lift} for r in hits.itertuples()]
    out = pd.DataFrame(rows).sort_values(metric, ascending=False)
    return out.drop_duplicates("item").head(top_k).reset_index(drop=True)


def filter_rules(rules, item=None, min_support=0.0, min_confidence=0.0, min_lift=0.0, side="any"):
    """Rules mentioning `item` (antecedent, consequent or any side) and meeting metric thresholds."""
    r = rules[(rules["support"] >= min_support) & (rules["confidence"] >= min_confidence) & (rules["lift"] >= min_lift)]
    if item:
        item = item.strip().lower()
        ante = r["antecedents"].map(lambda a: item in a)
        cons = r["consequents"].map(lambda c: item in c)
        r = r[{"antecedent": ante, "consequent": cons}.get(side, ante | cons)]
    return r


def rules_to_frame(rules):
    """Rules with itemsets as 'a|b' strings (CSV-friendly)."""
    out = rules.copy()
    for c in ("antecedents", "consequents"):
        out[c] = out[c].map(lambda s: "|".join(sorted(s)))
    return out


def rules_from_csv(path):
    """Read exported rules back, restoring frozenset antecedents/consequents."""
    out = pd.read_csv(path)
    for c in ("antecedents", "consequents"):
        out[c] = out[c].map(lambda s: frozenset(str(s).split("|")))
    return out
