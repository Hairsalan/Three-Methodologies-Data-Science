# Code and Artifact Walkthrough: CRISP-DM Telco Churn

## 1. How the pieces fit together

```
raw CSV ──get_data()──► load_raw() ──► prepare() = clean() + add_features() ──► X[FEATURES]
                                                                                   │
              Pipeline[ ColumnTransformer(StandardScaler, OneHotEncoder) ─► LogisticRegression ]
                                                                                   │
           joblib ► models/churn_model.joblib  +  models/model_metadata.json (threshold 0.33)
                                                                                   │
                 app/streamlit_app.py  ·  app/batch_score.py  ·  tests/test_telco_churn.py
```

**Single source of truth.** `src/telco_churn.py` holds all row-level logic. `notebooks/build_notebook.py`
copies this file *verbatim* into a notebook cell, so the notebook runs stand-alone on Colab. The app and the tests
import the same file. Training and serving therefore use the same transformation code.

## 2. Files

| File | Purpose | Key contents |
|---|---|---|
| `src/telco_churn.py` | Reusable logic | `get_data` (local → Kaggle API → public URL), `missing_input_columns`, `validate_input` (columns, levels, ranges), `clean`, `add_features`, `prepare`, `build_preprocessor`, `classification_metrics`, `expected_profit`, `risk_band`, `recommended_actions` (heuristic), `cramers_v`, `psi` (numeric + categorical), `max_share_shift`, `expected_calibration_error` |
| `notebooks/build_notebook.py` | Generates the notebook | Markdown and code for every CRISP-DM phase. Inserts `observations.md` sections |
| `notebooks/observations.md` | Result interpretation | Written *after* inspecting executed outputs; keys `p2`, `p4`, `p5`, `findings`, `conclusion` (Phases 1, 3, 6 have results blocks in the builder) |
| `notebooks/01_CRISP_DM_Telco_Churn.ipynb` | Main deliverable | Executed, with all outputs and figures |
| `app/streamlit_app.py` | Interactive scorer | Tabs: single customer (probability, band, actions), batch CSV (download scores), model metadata |
| `app/batch_score.py` | CLI scorer + shared batch logic | `python app/batch_score.py in.csv out.csv`; `read_upload` (parse errors → clear message) and `score` (runs `validate_input` first) |
| `tests/test_telco_churn.py` | 37 tests | Cleaning (incl. blank charges at tenure > 0), features, ROC-AUC and PR-AUC vs hand calculations, profit, risk bands, Cramér's V, PSI, ECE, data-source fallback, preprocessing fit-rows mechanism check, input validation (0-byte, binary, ragged, unknown levels, out-of-range), real data, saved model, batch scorer, Streamlit AppTest |
| `models/churn_model.joblib` | Fitted Pipeline (2 kB) | Logistic regression, C = 0.1 |
| `models/model_metadata.json` | Model card (machine-readable) | Threshold, High cut-off, features, CV and test metrics, recall CI, versions |
| `models/monitoring_reference.csv` | Drift reference | Training values of monitored features + OOF scores |
| `reports/verification_log.md` | Evidence | Verbatim outputs of notebook check, tests, CLI and live server health check |
| `models/*_metrics_all_models.csv` | Result tables | CV and test metrics for all four models |
| `figures/*.png` | Exported figures | Prefix = CRISP-DM phase (p2, p3, p4, p5) + app screenshot |

## 3. Notebook map

| Section | Main code | Output artifacts |
|---|---|---|
| 0 Setup | paths, seed, `savefig`, data source switch | `data/Telco-Customer-Churn.csv` |
| 1 Business Understanding | `BUSINESS`, `SUCCESS_CRITERIA`, break-even | — |
| 2 Data Understanding | quality dict, consistency checks, Cramér's V, EDA plots | 4 figures `p2_*` |
| 3 Data Preparation | `prepare`, stratified split, 7 asserted checks, gender re-check on train, twin count | 1 figure `p3_prepared_features_and_split` |
| 4 Modeling | `GridSearchCV` × 4, parsimony rule, OOF thresholds, LR coefficients | 3 figures `p4_*` |
| 5 Evaluation | 5.1a metrics · 5.1b bootstrap CIs (metrics, profit, differences) · 5.1c Brier/ECE · 5.1d profit and sensitivity · 5.1e single + grouped permutation importance · 5.1f independent segments and conditional tables · 5.1g allocation by group · 5.1h criteria | 3 figures `p5_*` |
| 6 Deployment | save + reload check, serving-path check, full-file batch scoring, PSI + share-shift monitoring demo | `models/*` |

## 4. Reproducing everything

```bash
pip install -r requirements.txt
python notebooks/build_notebook.py          # only needed after editing src/ or the builder
jupyter nbconvert --to notebook --execute --inplace notebooks/01_CRISP_DM_Telco_Churn.ipynb
python -m pytest -q                         # expected: 37 passed
bash ../tools/verify_project.sh 01_CRISP_DM_Telco_Churn notebooks/01_CRISP_DM_Telco_Churn.ipynb app/streamlit_app.py 8599   # from repo root
streamlit run app/streamlit_app.py
```

Randomness is fixed with `random_state=42` (split, CV folds, forests, bootstrap). Re-running reproduces
the reported numbers with the library versions in `requirements.txt`.

## 5. Where each verification requirement is evidenced

| Requirement | Evidence |
|---|---|
| Dataset loads | Notebook §0 output `(7043, 21)`; `test_real_data_preparation` |
| Cleaning works | §2.4 quality table; §3 asserted checks; `test_clean_*` |
| No target leakage | §3 checks; Pipeline-only preprocessing; `test_preprocessor_statistics_come_only_from_fit_rows` (mechanism check; the notebook's own split is evidenced by the §3 assertions); OOF threshold; §5.2 review; temporal caveat (§3) |
| Train/test separation | Disjoint-index assertion; test used only in §5 |
| Models train | §4 CV table (fit times recorded) |
| Metrics correct | `test_metrics_against_hand_calculation`, `test_pr_auc_against_hand_calculation`, `test_expected_calibration_error`, `test_psi_numeric_and_categorical` |
| Visualisations generated | `figures/` (11 notebook figures + app screenshot) |
| Artifacts reload | §6 `np.allclose` assertion; `test_saved_model_loads_and_scores_raw_rows` |
| Deployment works | `test_streamlit_app_runs`, `test_batch_scorer`, `test_batch_scorer_rejects_*`, `test_upload_errors_become_value_errors` (the app's batch tab calls the same `read_upload` + `score`); live health check recorded in `reports/verification_log.md`; screenshot |
