# Project 3: Market Basket Analysis with KDD

**Research question:** *Can we discover meaningful purchasing patterns and associations between products in grocery
transactions?*

**Dataset:** Kaggle *Groceries dataset* (`heeraldedhia/groceries-dataset`): 38,765 item lines (member, date, item) from
2014–2015, with 3,898 members and 167 products. 38,006 lines remain after removing 759 exact duplicates.
**Methodology:** KDD (Fayyad, Piatetsky-Shapiro & Smyth, 1996): Selection → Preprocessing → Transformation → Data Mining →
Interpretation/Evaluation, implemented phase by phase in one executable notebook.

## Headline results (all numbers are from the executed notebook)

| | Transaction level (member + date) | Customer level (member, 2 years) |
|---|---|---|
| Baskets / mean distinct items | 14,963 / 2.54 | 3,898 / 8.92 |
| Apriori parameters | support ≥ 0.001 (≥ 15 trips), max 3 items | support ≥ 0.02, confidence ≥ 0.3, max 3 items |
| Rules with lift > 1 (criteria 1–2) | 240 (median lift 1.12, max confidence 0.26) | 790 (median lift 1.20, median confidence 0.43) |
| Fisher exact test, FDR 5% (textbook test) | 0 | **618** |
| Size-preserving curveball null, FDR 5% (criterion 3) | **0** (year-stratified; smallest q 0.066) | **0** (smallest q 0.23) |
| Same null, empirical Monte Carlo q (B = 1,999; resolution-limited) | 0 (smallest q 0.060) | 0 (smallest q 0.066) |
| Sensitivity: normal-tail q (better calibrated at customer level) | 32 | 15 (7 itemsets) |
| Lift > 1 in 2014 and in 2015 (criterion 4) | 52 | 629 |
| **Validated rules (all four criteria)** | **0** | **0** |

* **No association rule was validated under the criteria declared before mining.** The textbook significance test would
  have reported 618 "significant" customer-level rules. Against a null model that keeps every basket's size and every
  item's frequency, none passes, because large baskets contain many items by size alone.
* **Strength of the negative result.** At trip level it is well supported: the amended tail p-value matches the Monte
  Carlo p-value where decisions are made. At customer level it is **inconclusive**: the amended tail p-value is about 3×
  conservative there. The better-calibrated normal tail would pass 15 rules (7 itemsets, mostly involving sausage and
  yogurt), and a year effect cannot be excluded for them. Those rules are reported as exploratory, not as discoveries.
* **There is a structural break at the year boundary.** Mean basket size is about 2.26 in every 2014 quarter and about 2.86
  in every 2015 quarter. Meat products become 2–7× more frequent in 2015. With a pooled null model 22 trip-level rules passed;
  with randomisation within year, none did. The top-lift rule {sausage} → {whole milk, yogurt} (lift 2.18) occurs only in 2015.
* The closest candidates, {napkins} ↔ {pastry} and {brown bread} ↔ {canned beer} (q = 0.066), are exploratory findings, offered as
  hypotheses for a controlled in-store test, not as statistically significant discoveries.
* Two methodological corrections, both made after the first run and both documented in the notebook and `critique_log.md`:
  1. Monte Carlo p-values with B = 499 could not reach FDR significance at all, so B was raised to 1,999 and a conservative
     tail p-value was added.
  2. The year stratification described above.

## Repository layout

```
03_KDD_Groceries/
├── notebooks/
│   ├── 03_KDD_Groceries.ipynb      <- main deliverable (executed, with outputs)
│   ├── build_notebook.py           <- generates the notebook (embeds src/ verbatim)
│   └── observations.md             <- result write-ups inserted into the notebook
├── src/groceries_kdd.py            <- loading, preprocessing, baskets, Apriori wrapper, curveball null model, FDR, explorer helpers
├── app/rule_explorer.py            <- Streamlit rule explorer (filter rules, basket suggestions, method & caveats)
├── app/requirements.txt            <- minimal requirements for hosting the app
├── tests/test_groceries_kdd.py     <- pytest tests (preprocessing, baskets, metrics vs hand calculations, null model, app)
├── models/                         <- rules_transaction.csv, rules_customer.csv, rules_metadata.json
├── figures/                        <- figures exported by the notebook (prefix = KDD phase k1–k5) + app screenshot
├── reports/                        <- methodology report, Medium article, walkthrough, demo script, deployment guide, verification log
├── critique_log.md                 <- two-cycle critical review record
├── data/README.md                  <- data download instructions (raw data is not committed)
└── requirements.txt
```

## Quick start

```bash
# from this folder
python -m venv .venv && .venv/Scripts/activate        # Windows (use .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks/03_KDD_Groceries.ipynb
python -m pytest -q
streamlit run app/rule_explorer.py                    # opens http://localhost:8501
```

The null-model randomisations take about 20 minutes on the test machine (1,180 s measured). Set `N_NULL = 499` in §5.2 for a
quick run (about 8 minutes of randomisations). With fewer randomisations the Monte Carlo p-values are coarser; the conclusions in this README come from B = 1,999.

**Google Colab:** upload `notebooks/03_KDD_Groceries.ipynb` and choose *Runtime → Run all*. The notebook is self-contained
(the project module is embedded) and downloads the data automatically. Set `DATA_SOURCE = "kaggle"` or `"upload"` to use the
Kaggle API or a manual upload instead (see `data/README.md`).

## Documents
* [Academic methodology report](reports/methodology_report.md)
* [Medium article draft](reports/medium_article.md) (a draft; not published)
* [Code and artifact walkthrough](reports/walkthrough.md)
* [Demo video script and recording checklist](reports/demo_video_script.md)
* [Deployment guide](reports/deployment.md) (the app has **not** been deployed publicly)
* [Verification log](reports/verification_log.md)
* [Critique log (two AI review cycles)](critique_log.md)
