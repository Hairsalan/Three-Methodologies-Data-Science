"""Streamlit rule explorer for the KDD Groceries project.

Run from the project folder:  streamlit run app/rule_explorer.py
Reads the rule sets exported by the notebook (models/rules_*.csv, models/rules_metadata.json).
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from groceries_kdd import filter_rules, recommend, rules_from_csv  # noqa: E402

st.set_page_config(page_title="Groceries rule explorer (KDD)", layout="wide")


@st.cache_data
def load(level):
    return rules_from_csv(PROJECT_DIR / "models" / f"rules_{level}.csv")


meta = json.loads((PROJECT_DIR / "models" / "rules_metadata.json").read_text())

st.title("Groceries association-rule explorer: KDD project")
st.info("Rules describe **co-occurrence**, not cause and effect. A rule is marked **validated** only if it beats a null model "
        "that keeps basket sizes and item popularity (per year at trip level; FDR 5%) *and* has lift > 1 in both 2014 and 2015. "
        "The data has a break at the year boundary (bigger baskets, different item mix in 2015), so a high pooled lift can reflect "
        "two items both being more common in 2015: compare it with the year-adjusted lift. "
        "Unvalidated rules are candidate patterns: treat them as hypotheses to test, for example with an A/B test.")

with st.sidebar:
    level = st.radio("Basket level", ["transaction", "customer"],
                     format_func=lambda v: {"transaction": "Shopping trip (member + date)",
                                            "customer": "Customer (2-year history)"}[v])
    rules = load(level)
    st.caption(f"{len(rules)} rules mined from {meta['baskets'][level]:,} baskets; "
               f"{int(rules['validated'].sum())} validated.")
    only_valid = st.checkbox("Show validated rules only", value=False)
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.01)
    min_lift = st.slider("Minimum lift", 1.0, float(max(1.01, rules["lift"].max())), 1.0, 0.01)
    min_count = st.number_input("Minimum number of baskets", 0, int(rules["count"].max()), 0)

if only_valid:
    rules = rules[rules["validated"]]
rules = rules[rules["count"] >= min_count]
items = sorted({i for s in pd.concat([rules["antecedents"], rules["consequents"]]) for i in s})

tab_rules, tab_basket, tab_about = st.tabs(["Explore rules", "Basket suggestions", "Method & caveats"])

with tab_rules:
    c1, c2 = st.columns([2, 1])
    item = c1.selectbox("Item (optional)", [""] + items)
    side = c2.radio("Item appears in", ["any", "antecedent", "consequent"], horizontal=True)
    shown = filter_rules(rules, item or None, min_confidence=min_conf, min_lift=min_lift, side=side)
    st.write(f"**{len(shown)} rules** match.")
    cols = ["rule", "count", "support", "confidence", "lift", "lift_year_adjusted", "null_adjusted_lift", "q_null_tail", "lift_2014", "lift_2015", "validated"]
    st.dataframe(shown.sort_values("lift", ascending=False)[cols].round(4), use_container_width=True, hide_index=True)
    st.download_button("Download these rules (CSV)", shown[cols].to_csv(index=False), f"rules_{level}_filtered.csv", "text/csv")

with tab_basket:
    basket = st.multiselect("Items in the basket", items, default=[i for i in ["sausage", "yogurt"] if i in items])
    k = st.slider("Number of suggestions", 1, 10, 5)
    if basket:
        rec = recommend(basket, filter_rules(rules, min_confidence=min_conf, min_lift=min_lift), top_k=k)
        if rec.empty:
            st.write("No rule's antecedent is contained in this basket (with the current filters).")
        else:
            st.dataframe(rec.round(3), use_container_width=True, hide_index=True)
            st.caption("Ranked by lift. Confidence is the share of baskets with the antecedent that also contained the item.")

with tab_about:
    st.markdown(f"""
* **Data:** Kaggle Groceries dataset, {meta['preprocessing']['rows_out']:,} item lines after removing
  {meta['preprocessing']['duplicate_lines_removed']} duplicate lines; {meta['items']} items.
* **Mining:** Apriori. Transaction level: min support {meta['params']['transaction']['min_support']};
  customer level: min support {meta['params']['customer']['min_support']}, min confidence {meta['params']['customer']['min_confidence']}.
* **Validation criteria:** {'; '.join(meta['criteria'])}. Null model: {meta['n_null']} curveball randomisations.
* **Validated rules:** transaction {meta['validated_rules']['transaction']}, customer {meta['validated_rules']['customer']}.
* The app runs locally and is not deployed publicly.
""")
