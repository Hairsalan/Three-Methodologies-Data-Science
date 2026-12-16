# Code and Artifact Walkthrough: SEMMA Adult Income

## 1. How the pieces fit together

```
adult.data / adult.csv ──get_data()──► load_raw() ──► encode_target() ──► drop duplicates
        │                                                                     │
        │                              stratified 60/20/20 split (income × sex) ► train / validation / test
        ▼                                                                     │
  modify(): Unknown categories, No-pay, marital_group, native_region, log1p, drop fnlwgt/education
                                                                              │
  Pipeline[ ColumnTransformer(StandardScaler, OneHotEncoder) ─► HistGradientBoostingClassifier ]   (unaware features)
                                                                              │
  joblib ► models/income_model.joblib  +  models/model_metadata.json (threshold 0.36, fairness metrics, intended use)
                                                                              │
  app/streamlit_app.py · app/batch_score.py (validate_input ► modify ► model) · tests/test_adult_income.py
```

**Single source of truth.** `src/adult_income.py` holds all row-level logic. `notebooks/build_notebook.py` copies it
*verbatim* into the notebook (Colab self-contained). The app and the tests import the same file.

## 2. Files

| File | Purpose | Key contents |
|---|---|---|
| `src/adult_income.py` | Reusable logic | `get_data` (local → Kaggle API → UCI), `load_raw` (both formats, `?` → NaN), `encode_target`, `modify`, `build_preprocessor`, `classification_metrics`, `group_metrics` (selection rate, TPR, FPR, precision, n_pos), `wilson_ci`, `fairness_summary` (DP ratio/difference, equal opportunity, equalized odds, precision difference), `age_band`, `expected_calibration_error`, `validate_input`, `prepare_for_scoring` |
| `notebooks/build_notebook.py` | Generates the notebook | Markdown + code for every SEMMA phase; inserts `observations.md` sections |
| `notebooks/observations.md` | Result interpretation | Written after inspecting outputs; keys `sample`, `explore`, `model`, `assess`, `findings`, `conclusion` |
| `notebooks/02_SEMMA_Adult_Income.ipynb` | Main deliverable | Executed, with all outputs and figures |
| `app/streamlit_app.py` | Scoring interface | Intended-use warning; tabs: single person (no sex/race inputs), batch CSV, model & fairness |
| `app/batch_score.py` | CLI + shared batch logic | `read_upload` (parse errors → clear message; headerless UCI layout with 14 or 15 columns detected), `score` (validate → modify → model) |
| `tests/test_adult_income.py` | 41 tests | Target encoding, `modify`, unaware feature set, real-file load (shape, missing, duplicates), preprocessing fit-rows mechanism check, metrics and fairness vs hand calculations, ECE incl. tied scores, Wilson CI, age bands, data-source fallback, input validation (12 bad-value cases incl. unknown country, non-integer, Husband + non-married or spouse-absent; missing columns; empty), malformed uploads, capitalised headers, saved model + metadata, UCI layout, **sex/race cannot change a score**, Streamlit AppTest |
| `models/income_model.joblib` | Fitted Pipeline | HistGradientBoosting (unaware), lr 0.1, 200 trees, 15 leaves, `early_stopping=False` |
| `models/model_metadata.json` | Model card | Features, threshold, partitions, test metrics, fairness metrics, intended use, versions |
| `models/validation_tuning_log.csv` | All 132 validation configurations | Params, PR-AUC, ROC-AUC, fit time |
| `models/test_metrics_all_models.csv`, `subgroup_metrics.csv`, `fairness_summary.csv` | Assess tables | |
| `figures/s*_*.png` | 13 notebook figures | Prefix = SEMMA phase (s1 Sample … s5 Assess) + `app_screenshot.png` |
| `reports/verification_log.md` | Evidence | Notebook error count, tests, CLI, live server check |

## 3. Notebook map

| Section | Main code | Figures |
|---|---|---|
| Introduction, 0 Setup | research question, intended use, `DATA_SOURCE` switch | — |
| 1 Sample | dedup; SRS vs stratified simulation; 60/20/20 split; χ²/KS/SMD | `s1_sampling_design_variance` |
| 2 Explore (train only) | profiles, skew, missingness mechanism, top-codes, redundancy, relationship × sex, MI, base rates | `s2_*` (4) |
| 3 Modify | `modify()`, before/after table, two feature sets | `s3_modify_effects` |
| 4 Model | 132 configurations on validation, grid-edge check (both feature sets) + top-5 boosting table, rules 1–3, tree rules, LR coefficients | `s4_tree_tuning`, `s4_decision_tree_top` |
| 5 Assess | test table, curves, lift table, bootstrap (incl. paired differences, ECE, full vs unaware F1/recall/accuracy), learning curve (3 subsamples), permutation importance, subgroups with Wilson CIs (sex, race, ordered age, sex × race), ≥ 30-positive sensitivity view, sex-gap CIs, proxy AUC + proxy-removal ablation, per-sex threshold experiment, ethics, decision | `s5_*` (5) |
| Beyond SEMMA | save, reload check, raw-row serving path | `models/*` |

## 4. Reproducing everything
```bash
pip install -r requirements.txt
python notebooks/build_notebook.py        # only after editing src/ or the builder
jupyter nbconvert --to notebook --execute --inplace notebooks/02_SEMMA_Adult_Income.ipynb
python -m pytest -q                       # expected: 41 passed
streamlit run app/streamlit_app.py
```
All randomness uses `random_state=42`. Execution takes a few minutes, mostly the 132-configuration grid (800-tree boosting runs), the learning curve and the bootstraps.

## 5. Where each verification requirement is evidenced

| Requirement | Evidence |
|---|---|
| Dataset loads | §0 `(32561, 15)`; `test_load_raw_real_file` |
| Cleaning / Modify works | §3 before/after table (0 missing cells); `test_modify_*` |
| No leakage | Duplicates removed before split; Explore on train only; encoders inside the Pipeline; tuning and threshold on validation; test used only in §5; `test_preprocessor_statistics_come_only_from_fit_rows` (mechanism check) |
| Train/validation/test separation | Disjointness assertion (§1.4); representativeness via standardized mean differences (§1.5; χ²/KS as a secondary check) |
| Models train | §4 tuning log with fit times |
| Metrics correct | `test_classification_metrics_hand_calculation`, `test_group_metrics_and_fairness_summary_hand_calculation`, `test_expected_calibration_error` |
| Visualisations | `figures/` (13 + screenshot) |
| Artifacts reload | reload `np.allclose` assertion; `test_saved_model_and_metadata_are_consistent` |
| Interface works | `test_streamlit_app_runs_and_scores`, `test_batch_scorer_*`, `test_upload_errors_become_value_errors`; `reports/verification_log.md`; `figures/app_screenshot.png` |
