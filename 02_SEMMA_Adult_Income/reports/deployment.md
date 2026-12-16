# Deployment Guide: Adult Income Scorer

**Status:** runs and is verified **locally**. It has **not** been deployed to any public host.

**Intended use:** teaching and aggregate analysis. **Not** for decisions about individuals (credit, employment, housing,
benefits, pricing). The model reproduces 1994 income disparities (see `methodology_report.md` §6.2–6.3).

## Artifacts
| File | Description |
|---|---|
| `models/income_model.joblib` | scikit-learn `Pipeline` (preprocessing + HistGradientBoosting), trained on the 60% training partition |
| `models/model_metadata.json` | Feature list (no sex/race), threshold 0.36, partitions, test and fairness metrics, intended use, library versions |
| `src/adult_income.py` | `prepare_for_scoring()` = `validate_input()` + `modify()`; must be applied to raw rows before scoring |

The pickle is tied to scikit-learn 1.7.2 (see the metadata). With another version, re-run the notebook.

## Local run
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py            # http://localhost:8501
python app/batch_score.py input.csv output.csv
```
**Batch input:** a CSV with Kaggle-style (`education.num`) or UCI-style (`education_num`) column names, or the raw headerless UCI
layout (14 columns, or 15 with the label). Required: age, workclass, education_num, marital_status, occupation, relationship, capital_gain, capital_loss,
hours_per_week, native_country. `fnlwgt`, `education`, `sex`, `race` and `income` are optional and ignored. `?` is accepted for
workclass, occupation and native_country.
**Output:** `row, p_income_gt_50k, predicted_gt_50k`.
**Rejected with a clear message:** empty or non-UTF-8 files, unparseable CSV, missing columns, unknown category levels (including
countries; use `Other` for a country not in the data), missing required values, non-integer values or numbers outside the 1994
ranges (e.g. age outside 17–90), and Husband/Wife records with a non-married status.

## Optional: Streamlit Community Cloud (not done)
1. Push the repository to GitHub (`models/` must be committed; `data/` is not needed by the app).
2. On share.streamlit.io choose the repo and main file `02_SEMMA_Adult_Income/app/streamlit_app.py`.
3. `app/requirements.txt` next to the main file holds the minimal runtime set. No secrets are required.
4. Keep the intended-use warning. Do not remove it for a public deployment.

## Operational notes
* **No individual decisions.** If the scorer were ever considered for a real decision process, it would first need current
  data, legal review (anti-discrimination law), an explicit fairness criterion chosen with the affected stakeholders, and
  human oversight. A per-group threshold (as in the notebook's mitigation experiment) may itself be unlawful in some domains.
* **Drift:** SEMMA ends at Assess, so no monitoring is built in. Any reuse should compare input distributions (e.g. PSI as
  in Project 1) and the selection rate per group against `models/subgroup_metrics.csv` before trusting the scores.
* **Retraining:** re-run the notebook. The rules declared in §4 select the model and threshold automatically. Re-check the
  Assess outputs, especially the subgroup tables.
