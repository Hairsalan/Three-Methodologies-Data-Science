# Project 1: Customer Churn Prediction with CRISP-DM

**Research question:** *Can we identify customers likely to leave a telecommunications provider and generate actionable retention recommendations?*

**Dataset:** IBM Telco Customer Churn: 7,043 customers, 21 columns, 26.5% churn.
**Methodology:** CRISP-DM. All six phases are implemented in one executable notebook.

## Headline results (held-out test set, 1,409 customers; all numbers are from the executed notebook)

| Model | ROC-AUC | PR-AUC | Precision* | Recall* | F1* |
|---|---|---|---|---|---|
| Dummy (prior) | 0.500 | 0.265 | 0.000 | 0.000 | 0.000 |
| **Logistic regression (selected)** | **0.841** [0.818–0.862] | **0.634** [0.580–0.683] | **0.537** | **0.717** [0.669–0.760] | **0.614** |
| Random forest | 0.844 | 0.653 | 0.563 | 0.698 | 0.623 |
| Gradient boosting | 0.848 | 0.660 | 0.571 | 0.666 | 0.615 |

\* At each model's own profit-optimal threshold, chosen on out-of-fold *training* predictions (LR: 0.33).

* Logistic regression was selected by a **rule declared before modeling**: the ensembles were within one CV standard deviation of LR (corrected paired t-test p = 0.37 / 0.52), so the simpler model wins. Profit differences between models have 95% CIs that include 0.
* The top-10% risk decile churns at **75%** (lift 2.83×).
* Under the stated campaign assumptions the model policy earns **+$15,250** (95% CI $11.6k–$18.6k) on the test set, vs **−$14,350** for contacting everyone.
* Highest-risk segment: new (≤12 months) month-to-month fiber customers, **70% churn**.

## Repository layout

```
01_CRISP_DM_Telco_Churn/
├── notebooks/
│   ├── 01_CRISP_DM_Telco_Churn.ipynb   <- main deliverable (executed, with outputs)
│   ├── build_notebook.py               <- generates the notebook (embeds src/ verbatim)
│   └── observations.md                 <- result write-ups inserted into the notebook
├── src/telco_churn.py                  <- cleaning, features, metrics (shared by notebook/app/tests)
├── app/streamlit_app.py                <- interactive + CSV batch churn scorer
├── app/batch_score.py                  <- command-line batch scorer (also used by the app's batch tab)
├── app/requirements.txt                <- minimal requirements for hosting the app
├── tests/test_telco_churn.py           <- 37 pytest tests (data, metrics, monitoring, input validation, artifacts, app)
├── models/                             <- churn_model.joblib, model_metadata.json, metric tables
├── figures/                            <- all figures exported by the notebook + app screenshot
├── reports/                            <- methodology report, Medium article, walkthrough, demo script, deployment guide
├── critique_log.md                     <- two-cycle critical review record
├── data/README.md                      <- data download instructions (raw data is not committed)
└── requirements.txt
```

## Quick start

```bash
# from this folder
python -m venv .venv && .venv/Scripts/activate        # Windows (use .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_CRISP_DM_Telco_Churn.ipynb   # downloads data, trains, saves model
python -m pytest -q                                   # 37 tests
streamlit run app/streamlit_app.py                    # opens http://localhost:8501
python app/batch_score.py data/Telco-Customer-Churn.csv scores.csv
```

**Google Colab:** upload `notebooks/01_CRISP_DM_Telco_Churn.ipynb` and choose *Runtime → Run all*. The notebook is self-contained (the project module is embedded) and downloads the data automatically. Set `DATA_SOURCE = "kaggle"` or `"upload"` to use the Kaggle API or a manual upload instead (see `data/README.md`).

## Documents
* [Academic methodology report](reports/methodology_report.md)
* [Medium article draft](reports/medium_article.md) (not published)
* [Code and artifact walkthrough](reports/walkthrough.md)
* Video walkthrough: will be provided separately
* [Deployment guide](reports/deployment.md)
* [Verification log](reports/verification_log.md) (verbatim outputs of tests, CLI, live server check)
* [Critique log](critique_log.md)

## Verified environment
Python 3.10.4, Windows 10, pandas 2.3.3, scikit-learn 1.7.2. Full notebook run: about 1 minute on a laptop CPU.
