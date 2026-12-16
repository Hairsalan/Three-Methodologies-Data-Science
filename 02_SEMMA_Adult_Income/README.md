# Project 2: Income Prediction with SEMMA

**Research question:** *Can demographic and employment attributes predict whether a person's annual income exceeds $50K,
and how does the model perform across demographic groups?*

**Dataset:** UCI / Kaggle Adult Census Income: 32,561 records from the 1994 US Census (32,537 after removing 24 exact duplicates), 24.1% >50K.
**Methodology:** SEMMA (Sample → Explore → Modify → Model → Assess), implemented phase by phase in one executable notebook.

## Headline results (test partition, 6,508 records; all numbers are from the executed notebook)

| Model (unaware feature set: no sex, no race) | ROC-AUC | PR-AUC | Precision* | Recall* | F1* | Brier |
|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.500 | 0.241 | 0.000 | 0.000 | 0.000 | 0.183 |
| Logistic regression | 0.900 | 0.736 | 0.640 | 0.746 | 0.689 | 0.107 |
| Decision tree | 0.909 | 0.784 | 0.644 | 0.759 | 0.697 | 0.100 |
| **Gradient boosting (selected)** | **0.928** [0.921–0.934] | **0.829** [0.814–0.845] | **0.690** | **0.774** | **0.729** | **0.089** |

\* At each model's F1-optimal threshold chosen on the *validation* partition (selected model: 0.36).

* Model, feature set and threshold were chosen by **rules declared before modeling**, on the validation partition.
  The test partition was used for assessment. Some Assess analyses and the wider tuning grid were added in review cycle 1,
  after test results had been seen; selection still used validation data only (see `critique_log.md`).
* Removing sex and race causes no detectable ranking loss (ΔPR-AUC 95% CI [−0.003, +0.002]). **But** it does not remove the
  disparities. Removing the obvious proxies is a trade-off, not a fix: without `relationship` the TPR gap widens; without `relationship`
  and marital status the selection and FPR gaps narrow, but PR-AUC falls to 0.762.
* **Subgroups (sex).** Selection rate is 34.4% for men vs 12.2% for women, mirroring base rates of 30.6% vs 11.0%. TPR is 0.784 vs 0.716
  (gap 0.068, 95% CI [0.012, 0.127]), so high-earning women are missed more often. Per-sex thresholds remove the TPR gap
  (−0.014) at a cost of 0.009 F1, but the selection-rate gap remains (0.174) and the precision gap widens.
* **Intended use:** teaching and aggregate analysis. **Not** for decisions about individuals.

## Repository layout

```
02_SEMMA_Adult_Income/
├── notebooks/
│   ├── 02_SEMMA_Adult_Income.ipynb     <- main deliverable (executed, with outputs)
│   ├── build_notebook.py               <- generates the notebook (embeds src/ verbatim)
│   └── observations.md                 <- result write-ups inserted into the notebook
├── src/adult_income.py                 <- loading, Modify transformations, metrics, fairness, input validation
├── app/streamlit_app.py                <- single-person + CSV batch scoring with an intended-use warning
├── app/batch_score.py                  <- command-line batch scorer (also used by the app)
├── app/requirements.txt                <- minimal requirements for hosting the app
├── tests/test_adult_income.py          <- 41 pytest tests (Modify, metrics/fairness/ECE/Wilson vs hand calculations, validation, artifacts, app)
├── models/                             <- income_model.joblib, model_metadata.json, tuning log, test/subgroup/fairness tables
├── figures/                            <- all figures exported by the notebook (prefix = SEMMA phase s1–s5) + app screenshot
├── reports/                            <- methodology report, Medium article, walkthrough, demo script, deployment guide, verification log
├── critique_log.md                     <- two-cycle critical review record
├── data/README.md                      <- data download instructions (raw data is not committed)
└── requirements.txt
```

## Quick start

```bash
# from this folder
python -m venv .venv && .venv/Scripts/activate        # Windows (use .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/02_SEMMA_Adult_Income.ipynb   # downloads data, trains, saves model
python -m pytest -q                                   # 41 tests
streamlit run app/streamlit_app.py                    # opens http://localhost:8501
python app/batch_score.py data/adult.data scores.csv
```

**Google Colab:** upload `notebooks/02_SEMMA_Adult_Income.ipynb` and choose *Runtime → Run all*. The notebook is
self-contained (the project module is embedded) and downloads the data automatically. Set `DATA_SOURCE = "kaggle"` or
`"upload"` to use the Kaggle API or a manual upload instead (see `data/README.md`).

## Documents
* [Academic methodology report](reports/methodology_report.md)
* [Medium article draft](reports/medium_article.md) (a draft; not published)
* [Code and artifact walkthrough](reports/walkthrough.md)
* Video walkthrough: will be provided separately
* [Deployment guide](reports/deployment.md) (the app has **not** been deployed publicly)
* [Verification log](reports/verification_log.md)
* [Critique log (two AI review cycles)](critique_log.md)
