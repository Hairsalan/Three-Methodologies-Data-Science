"""Streamlit scoring interface for the SEMMA Adult income model.

Run from the project folder:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(APP_DIR.parent / "src"))
from adult_income import ALLOWED_LEVELS, NUMERIC_RANGES  # noqa: E402
from batch_score import load_model, read_upload, score  # noqa: E402

st.set_page_config(page_title="Adult income scorer (SEMMA)", layout="wide")
model, meta = load_model()

st.title("Income > $50K scorer: SEMMA project")
st.warning(
    "**Intended use: teaching and aggregate analysis only.** The model was trained on 1994 US census data and "
    "reproduces that period's income gaps (it selects men about 3x as often as women, and misses high-earning women "
    "more often). It must **not** be used to make decisions about individuals (credit, hiring, pricing, benefits).")

tab_single, tab_batch, tab_about = st.tabs(["Single person", "Batch CSV", "Model & fairness"])

with tab_single:
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", *NUMERIC_RANGES["age"], 38)
        education_num = st.slider("Education (years code, 9 = HS grad, 13 = Bachelors)", *NUMERIC_RANGES["education_num"], 10)
        hours = st.slider("Hours per week", *NUMERIC_RANGES["hours_per_week"], 40)
    with c2:
        workclass = st.selectbox("Workclass", ALLOWED_LEVELS["workclass"], index=ALLOWED_LEVELS["workclass"].index("Private"))
        occupation = st.selectbox("Occupation", ALLOWED_LEVELS["occupation"], index=ALLOWED_LEVELS["occupation"].index("Prof-specialty"))
        marital = st.selectbox("Marital status", ALLOWED_LEVELS["marital_status"],
                               index=ALLOWED_LEVELS["marital_status"].index("Never-married"))
    with c3:
        relationship = st.selectbox("Relationship", ALLOWED_LEVELS["relationship"],
                                    index=ALLOWED_LEVELS["relationship"].index("Not-in-family"))
        capital_gain = st.number_input("Capital gain ($)", 0, NUMERIC_RANGES["capital_gain"][1], 0, step=500)
        capital_loss = st.number_input("Capital loss ($)", 0, NUMERIC_RANGES["capital_loss"][1], 0, step=100)
        native = st.radio("Native country", ["United-States", "Other country"], horizontal=True)

    person = pd.DataFrame([{
        "age": age, "workclass": workclass, "education_num": education_num, "marital_status": marital,
        "occupation": occupation, "relationship": relationship, "capital_gain": capital_gain,
        "capital_loss": capital_loss, "hours_per_week": hours,
        "native_country": "United-States" if native == "United-States" else "Other"}])
    try:
        result = score(person).iloc[0]
        p = result.p_income_gt_50k
        st.metric("Estimated probability of income > $50K", f"{p:.1%}")
        st.write(f"Decision threshold (F1-optimal on validation data): **{meta['threshold']:.2f}** → "
                 f"predicted class: **{'> $50K' if result.predicted_gt_50k else '<= $50K'}**")
        st.caption("Sex and race are not inputs: the deployed model was trained without them. That does not make it "
                   "fair: its selection and error rates still differ by sex, and removing proxies such as relationship "
                   "trades one gap for another rather than removing them. See the Model & fairness tab.")
    except ValueError as err:
        st.error(str(err))

with tab_batch:
    st.write("Upload a CSV with the census columns (Kaggle `adult.csv` names, or the raw UCI layout without header). "
             "Required: " + ", ".join(f"`{c}`" for c in ["age", "workclass", "education_num", "marital_status",
                                                          "occupation", "relationship", "capital_gain",
                                                          "capital_loss", "hours_per_week", "native_country"]) +
             ". Missing workclass / occupation / native country (`?`) are allowed.")
    up = st.file_uploader("CSV file", type=["csv", "data", "txt"])
    if up is not None:
        try:
            raw = read_upload(up.getvalue())
            scored = score(raw)
            st.success(f"Scored {len(scored)} rows: {int(scored.predicted_gt_50k.sum())} predicted > $50K "
                       f"(mean probability {scored.p_income_gt_50k.mean():.3f}).")
            st.dataframe(scored.head(200), use_container_width=True)
            st.download_button("Download scores", scored.to_csv(index=False), "income_scores.csv", "text/csv")
        except ValueError as err:
            st.error(str(err))

with tab_about:
    tm = meta["test_metrics"]
    st.subheader(f"{meta['model_name']} ({meta['feature_set']} feature set)")
    st.write(f"Partitions: train {meta['partitions']['train']:,}, validation {meta['partitions']['validation']:,}, "
             f"test {meta['partitions']['test']:,} (stratified on income × sex).")
    st.table(pd.DataFrame({"test metric": ["ROC-AUC", "PR-AUC", "precision", "recall", "F1", "accuracy"],
                           "value": [tm["roc_auc"], tm["pr_auc"], tm["precision"], tm["recall"], tm["f1"],
                                     tm["accuracy"]]}).round(3))
    st.write("Fairness on the test partition (all groups; small race groups make the race gaps unstable):")
    st.dataframe(pd.DataFrame(meta["fairness_test"]).T.round(3), use_container_width=True)
