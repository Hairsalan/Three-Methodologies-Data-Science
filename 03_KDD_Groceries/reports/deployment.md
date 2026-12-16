# Deployment Guide: Groceries Rule Explorer

**Status:** runs and is verified **locally**. It has **not** been deployed to any public host.

**Intended use:** exploring the mined association rules *together with the evidence about them*. None of the rules passed
the project's validity and stability criteria (see `methodology_report.md` §6). The explorer is a tool for generating
hypotheses and for teaching, not a recommendation engine for production.

## Artifacts
| File | Description |
|---|---|
| `models/rules_transaction.csv` | 240 trip-level rules: support, count, confidence, lift, leverage, conviction, Fisher p/q, null-model mean/SD, Monte Carlo and tail p/q, pooled-null q, year-adjusted lift, lift 2014 / 2015, criteria flags |
| `models/rules_customer.csv` | 790 customer-level rules with the same columns (the year-stratified columns are empty: customer baskets span both years) |
| `models/rules_metadata.json` | Mining parameters, criteria, number of randomisations, preprocessing report, item supports, library versions |
| `src/groceries_kdd.py` | `rules_from_csv()`, `filter_rules()`, `recommend()` used by the app |

The CSVs are plain text (itemsets stored as `a|b`), so unlike a pickled model they do not depend on library versions.

## Local run
```bash
pip install -r requirements.txt
streamlit run app/rule_explorer.py          # http://localhost:8501
```
The app reads only `models/`. It needs neither the raw data nor the mining step.

**Features:**
* A sidebar to choose the basket level, filter by confidence, lift and count, and show validated rules only.
* *Explore rules:* filter by item and side, with a CSV download.
* *Basket suggestions:* the consequents of rules whose antecedent is in the chosen basket, ranked by lift.
* *Method & caveats:* the criteria and counts, read from the metadata.

## Optional: Streamlit Community Cloud (not done)
1. Push the repository to GitHub. `models/` must be committed; `data/` is not needed by the app.
2. On share.streamlit.io choose the repository and the main file `03_KDD_Groceries/app/rule_explorer.py`.
3. `app/requirements.txt` next to the main file holds the minimal runtime set. No secrets are required.
4. Keep the caveat banner. It explains why unvalidated rules must not drive decisions.

## Operational notes
* **Refreshing the rules:** re-run the notebook on new data. The criteria are fixed in the notebook and applied automatically.
  Check §3.6 (structural break) first: if the data mixes periods with different basket structure, keep the stratified null model.
* **If a rule is ever validated:** test it in the store before acting on it, for example with an adjacent-placement or
  coupon experiment against a control period. Association is not causation.
* **Monitoring:** not applicable to a descriptive rule set. A re-mined rule set should be compared with the previous one
  (rules gained or lost, lift changes) before it replaces it.
