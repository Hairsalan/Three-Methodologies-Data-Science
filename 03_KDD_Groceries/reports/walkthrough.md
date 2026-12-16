# Code and Artifact Walkthrough: KDD Groceries

## 1. How the pieces fit together

```
data/Groceries_dataset.csv  (downloaded: local file → Kaggle API → public mirror)
        │  load_raw()  (checks required columns)
        ▼
Phase 2  preprocess()           lower-case/strip labels, parse dates, drop invalid rows and 759 duplicate lines → 38,006 lines
        ▼
Phase 3  build_baskets()        transaction (member+date) / customer (member) baskets
         one_hot()              Boolean basket × item matrices (+ per-year matrices with the same columns)
        ▼
Phase 4  mine_rules()           mlxtend Apriori + association_rules → itemsets and rules (support, count, confidence, lift, leverage, conviction)
        ▼
Phase 5  fisher_pvalues()       exchangeable-basket test        ┐
         curveball()            size- and frequency-preserving   ├─ bh_fdr() → criterion 3
         null_model_test()      randomisation (per year = strata)┘
         stratified_lift()      year-adjusted lift
         rule_metrics_on()      per-year lift → criterion 4
         prune_redundant()      redundancy
        ▼
models/rules_transaction.csv, rules_customer.csv, rules_metadata.json   (rules_to_frame / rules_from_csv)
        ▼
app/rule_explorer.py            filter_rules(), recommend()  → Streamlit explorer
```

## 2. Files

| File | What it contains |
|---|---|
| `src/groceries_kdd.py` | All reusable logic. The notebook embeds this file verbatim, so the Colab notebook and the app use identical code. |
| `notebooks/build_notebook.py` | Generates the notebook: phase text, code cells and the `observations.md` sections. Edit this, not the `.ipynb`. |
| `notebooks/observations.md` | Result write-ups (`@@selection`, `@@preprocessing`, …), written from the executed outputs |
| `notebooks/03_KDD_Groceries.ipynb` | The executed deliverable |
| `app/rule_explorer.py` | Streamlit explorer: sidebar filters; tabs *Explore rules*, *Basket suggestions*, *Method & caveats* |
| `tests/test_groceries_kdd.py` | 21 tests (see §5) |
| `models/` | Exported rule sets with every evaluation column, plus metadata |
| `figures/` | `k1_monthly_activity`, `k3_basket_sizes_item_frequency`, `k3_structural_break`, `k4_support_sensitivity`, `k4_rules_support_confidence_lift`, `k4_top_items_lift_heatmap`, `k5_observed_vs_expected`, `k5_temporal_stability`, `app_screenshot` |

**Key functions:**
* `curveball(matrix, rng)`: the Strona et al. (2014) algorithm. It repeatedly picks two baskets and re-deals the items
  that only one of them contains, keeping both baskets' sizes and every item's total. The default is 5 trades per basket.
* `null_model_test(rules, onehot, n_null, seed, strata=None)`: counts each rule's itemset in `n_null` randomised matrices. It
  returns the null mean and SD, the null-adjusted lift, the Monte Carlo p/q, the tail p/q (the conservative max of normal and
  Poisson) and the normal-only p. With `strata` (the year), it randomises within each stratum.
* `stratified_lift(rules, onehot, strata)`: observed count / Σ_s n_s·supp_s(A)·supp_s(C).

## 3. Notebook map

| Phase | Sections | Main outputs |
|---|---|---|
| Setup | environment, data source switch (`DATA_SOURCE` = auto / kaggle / upload), embedded module | library versions, MD5 of the data file |
| 1 Selection | 1.1–1.5 | inventory, monthly activity figure, basket definitions, holdout design |
| 2 Preprocessing | 2.1–2.5 | label checks, shared-word review, duplicate analysis, `preprocess` report, anomalies |
| 3 Transformation | 3.1–3.6 | basket matrices with assertions, distributions figure, year matrices, **structural-break table and figure** |
| 4 Data Mining | 4.1–4.5 | support-sensitivity table and figure, parameters, itemsets, top rules, scatter, lift heatmap |
| 5 Interpretation/Evaluation | 5.1–5.6 | rule statistics; Fisher vs curveball (B = 1,999) with tail-p calibration; observed vs expected figure; temporal stability; redundancy; verdict table; recommendations |
| Using the knowledge | export | CSV/JSON export, reload check, `recommend()` example |
| Findings, limitations, conclusion, references | | |

## 4. Reproducing everything

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks/03_KDD_Groceries.ipynb
python -m pytest -q                       # expected: 21 passed
streamlit run app/rule_explorer.py
```
Results are deterministic: `RANDOM_STATE = 42` seeds the randomisations, and Apriori is exact.

## 5. Where each verification requirement is evidenced

| Requirement | Evidence |
|---|---|
| Notebook runs top to bottom | `reports/verification_log.md` (ERRORS: 0) |
| Missing values and duplicates handled | §2 `preprocess` report with assertions; `test_preprocess_cleans_labels_dates_and_duplicates`; `test_real_data_profile` (38,765 → 38,006 rows; 14,963 / 3,898 baskets; 167 items) |
| Basket and one-hot correctness | §3 assertions; `test_build_baskets_both_levels`, `test_one_hot_consistency_and_fixed_columns` |
| Support, confidence and lift correct | `test_rule_metrics_hand_calculation`, `test_rule_metrics_on_holdout` |
| Statistical machinery correct | `test_bh_fdr_matches_hand_calculation`, `test_curveball_preserves_margins_and_changes_matrix`, `test_null_model_detects_planted_association_and_not_noise`, `test_null_tail_pvalue_is_the_conservative_of_normal_and_poisson`, `test_stratified_null_and_lift_remove_a_pure_period_effect`, `test_fisher_pvalues_direction` |
| Exported rules consistent with the criteria | `test_exported_rules_are_consistent` (counts ≥ 15, lift > 1, q ≥ p, criterion flags match their definitions) |
| No leakage across the holdout | Criterion 4 uses per-year matrices built from separate line subsets (§3.5); the 2014-only mining in §5.3 never sees 2015 |
| App works | `test_rule_explorer_app_runs` (AppTest), live health check in the verification log, `figures/app_screenshot.png` |
| Data download routes | `test_get_data_uses_existing_file_without_network`, `test_get_data_falls_back_to_mirror`, `test_load_raw_rejects_wrong_columns` |
