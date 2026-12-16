"""Streamlit churn-risk scorer (CRISP-DM Phase 6: Deployment).

Run from the project folder:   streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR / "app"))
from telco_churn import FEATURES, prepare, recommended_actions, risk_band  # noqa: E402
from batch_score import read_upload, score as score_batch  # noqa: E402

st.set_page_config(page_title="Telco Churn Risk Scorer", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(PROJECT_DIR / "models" / "churn_model.joblib")
    meta = json.loads((PROJECT_DIR / "models" / "model_metadata.json").read_text())
    return model, meta


model, meta = load_model()
THRESHOLD = meta["threshold"]
HIGH_CUTOFF = meta["high_cutoff"]

st.title("Telco customer churn risk scorer")
st.caption(f"Model: {meta['model_name']} · operating threshold {THRESHOLD:.2f} "
           f"(chosen to maximise expected campaign profit) · test ROC-AUC "
           f"{meta['test_metrics']['roc_auc']:.3f}, PR-AUC {meta['test_metrics']['pr_auc']:.3f}. "
           "Scores are decision support for retention staff, not automated decisions.")

tab_single, tab_batch, tab_about = st.tabs(["Single customer", "Batch CSV", "About the model"])

with tab_single:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Account")
        tenure = st.slider("Tenure (months)", 0, 72, 5)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)",
                                                  "Credit card (automatic)"])
        monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 85.0, step=0.5)
        total = st.number_input("Total charges ($)", 0.0, 9000.0, float(round(monthly * tenure, 2)),
                                help="Defaults to tenure × monthly charges")
    with c2:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
    with c3:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = "No phone service" if phone == "No" else st.selectbox("Multiple lines", ["No", "Yes"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        addons = {}
        for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                    "StreamingTV", "StreamingMovies"]:
            addons[col] = ("No internet service" if internet == "No"
                           else st.selectbox(col, ["No", "Yes"]))

    row = {"gender": gender, "SeniorCitizen": senior, "Partner": partner,
           "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
           "MultipleLines": multiple, "InternetService": internet, **addons,
           "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
           "MonthlyCharges": monthly, "TotalCharges": total}
    X = prepare(pd.DataFrame([row]))[FEATURES]
    p = float(model.predict_proba(X)[0, 1])
    band = risk_band(p, THRESHOLD, HIGH_CUTOFF)
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn probability", f"{p:.1%}")
    m2.metric("Risk band", band)
    m3.metric("Contact in campaign?", "Yes" if p >= THRESHOLD else "No")
    st.progress(min(p, 1.0))
    if p >= THRESHOLD:
        st.subheader("Suggested retention actions (heuristic)")
        st.caption("Rules based on segment-level associations found in the analysis; "
                   "not a causal or customer-specific explanation.")
        for a in recommended_actions(row):
            st.write("•", a)
    else:
        st.info("Below the operating threshold: no retention offer recommended.")

with tab_batch:
    st.write("Upload a CSV with the same columns as the Telco dataset (`customerID` optional; "
             "a `Churn` column, if present, is ignored).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            out = score_batch(read_upload(up.getvalue()))   # parse + validate BEFORE preparing
        except ValueError as err:
            st.error(str(err))
        else:
            st.write(f"{len(out)} customers scored · {int(out.contact.sum())} recommended for contact")
            st.dataframe(out, use_container_width=True)
            st.download_button("Download scores", out.to_csv(index=False), "churn_scores.csv")

with tab_about:
    st.json(meta)
