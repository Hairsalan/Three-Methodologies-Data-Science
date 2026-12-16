# Deployment Guide: Telco Churn Scorer

**Status:** runs and is verified **locally**. It has **not** been deployed to any public host.

## Artifacts
| File | Description |
|---|---|
| `models/churn_model.joblib` | scikit-learn `Pipeline` (preprocessing + logistic regression). Created by the notebook |
| `models/model_metadata.json` | Threshold (0.33), High cut-off (0.656 = top decile of training OOF scores), feature list, metrics, library versions |
| `models/monitoring_reference.csv` | Reference distributions for drift monitoring |
| `src/telco_churn.py` | `prepare()` must be applied to raw rows before scoring |

The pickle is tied to the scikit-learn version in `model_metadata.json` (1.7.2). If you use a different
version, re-run the notebook to retrain.

## Local run
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py            # http://localhost:8501
python app/batch_score.py input.csv output.csv
```
The input CSV for batch scoring needs the 19 original Telco attribute columns (`customerID` optional; `Churn` ignored).
Output columns: `customerID, churn_probability, risk_band, contact`. Files are rejected with a clear message if they are empty, not UTF-8 CSV, missing columns, or contain unknown category levels, missing values or out-of-range numbers (`validate_input` in `src/`).

## Optional: Streamlit Community Cloud (not done)
1. Push the repository to GitHub (models/ must be committed; data/ is not needed by the app).
2. On share.streamlit.io choose the repo, branch and main file `01_CRISP_DM_Telco_Churn/app/streamlit_app.py`.
3. Streamlit Cloud installs a `requirements.txt` found next to the main file. `app/requirements.txt` holds the minimal runtime set (pandas, numpy, scikit-learn, joblib, scipy, streamlit). Do not use the full development requirements.
4. No secrets are required.

## Operational notes
* **Decision support only.** Retention staff review the suggestions; the app does not trigger offers automatically. The action suggestions are heuristic rules based on segment-level associations, not per-customer explanations.
* **Monitoring:** for each new batch, prepare the raw extract exactly like the model does, score it, and compare with
  `models/monitoring_reference.csv`. Numeric features: PSI > 0.1 investigate, > 0.25 retrain. Categorical features: PSI > 0.1
  **or** any level's share moving by more than 10 points (PSI alone missed a 22-point shift in the notebook demo).

```python
import json, joblib, pandas as pd, sys; sys.path.insert(0, "src")
from telco_churn import prepare, psi, max_share_shift, FEATURES
ref = pd.read_csv("models/monitoring_reference.csv")
model = joblib.load("models/churn_model.joblib")
new = prepare(pd.read_csv("new_batch.csv"))                 # fixes TotalCharges text -> number, etc.
new["score"] = model.predict_proba(new[FEATURES])[:, 1]    # score column for score drift
report = {c: round(psi(ref[c], new[c]), 3) for c in ["tenure", "MonthlyCharges", "TotalCharges", "score"]}
report.update({c: (round(psi(ref[c], new[c]), 3), round(max_share_shift(ref[c], new[c]), 3))
               for c in ["Contract", "InternetService", "PaymentMethod"]})
print(report)
```
* **Retraining:** quarterly, or on a monitoring trigger. Re-execute the notebook. Tests must pass before the new model replaces the old one.
* **Privacy:** uploaded CSVs are processed in memory and not stored by the app.
