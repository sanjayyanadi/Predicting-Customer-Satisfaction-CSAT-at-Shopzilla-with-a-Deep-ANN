"""Local deployment:  streamlit run app.py"""
import datetime as dt
import pandas as pd
import streamlit as st
from src.predict import CSATPredictor

st.set_page_config(page_title="Shopzilla CSAT Predictor", page_icon="📞", layout="wide")


@st.cache_resource
def load():
    return CSATPredictor()


P = load()
M = P.meta
st.title("📞 Shopzilla CSAT Predictor")
st.caption("ANN trained on one month of Shopzilla support interactions. Scores a ticket the moment it is "
           "resolved - before the customer answers any survey.")

tab1, tab2 = st.tabs(["Single ticket", "Batch scoring (CSV)"])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        channel = st.selectbox("Channel", M["categories"]["channel"])
        category = st.selectbox("Category", sorted(M["category_to_sub"]))
        sub = st.selectbox("Sub-category", M["category_to_sub"][category])
        product = st.selectbox("Product category", ["Unknown"] + M["categories"]["product_category"])
        city = st.selectbox("Customer city", M["cities"])
    with c2:
        agent = st.selectbox("Agent", M["agents"])
        sup = M["agent_to_supervisor"].get(agent, "Unknown")
        mgr = M["supervisor_to_manager"].get(sup, "Unknown")
        tenure = M["agent_to_tenure"].get(agent, "Unknown")
        st.text_input("Supervisor (from agent)", sup, disabled=True)
        st.text_input("Manager (from supervisor)", mgr, disabled=True)
        tenure = st.selectbox("Tenure bucket", M["categories"]["tenure"],
                              index=M["categories"]["tenure"].index(tenure) if tenure in M["categories"]["tenure"] else 0)
        shift = st.selectbox("Agent shift", M["categories"]["shift"])
    with c3:
        d = st.date_input("Issue reported (date)", dt.date(2023, 8, 15))
        t1 = st.time_input("Issue reported (time)", dt.time(11, 0))
        wait = st.number_input("Response time (minutes)", 0, 10000, 5, step=5)
        price = st.number_input("Item price (0 = unknown)", 0.0, 200000.0, 0.0, step=100.0)
        remarks = st.text_area("Customer remarks (optional, only available after the survey)")
    reported = dt.datetime.combine(d, t1)
    use_text = bool(remarks.strip())
    if st.button("Predict CSAT", type="primary"):
        r = P.predict_ticket(channel, category, sub, product, tenure, shift, sup, mgr, agent, city,
                             reported, reported + dt.timedelta(minutes=int(wait)),
                             item_price=price or None, remarks=remarks or None, use_text=use_text)
        k1, k2, k3 = st.columns(3)
        k1.metric("Expected CSAT (1-5)", f"{r.expected_csat:.2f}")
        k2.metric("P(dissatisfied, CSAT ≤ 2)", f"{r.p_dissatisfied:.1%}")
        k3.metric("Status", "⚠️ At risk" if r.at_risk else "✅ OK")
        st.bar_chart(pd.Series({f"CSAT {i}": r[f"p_csat_{i}"] for i in range(1, 6)}))
        st.caption(("Model: structured + remarks." if use_text else "Model: structured features only (real-time).")
                   + " Probabilities are calibrated; the at-risk flag uses a threshold tuned for F1 on validation data.")

with tab2:
    st.write("Upload a CSV in the original Shopzilla schema.")
    up = st.file_uploader("CSV file", type="csv")
    use_remarks = st.checkbox("Use Customer Remarks (post-survey model)")
    if up is not None:
        raw = pd.read_csv(up)
        out = pd.concat([raw, P.predict_raw(raw, use_text=use_remarks)], axis=1)
        st.metric("Tickets flagged at-risk", f"{int(out['at_risk'].sum()):,} / {len(out):,}")
        st.dataframe(out.head(200))
        st.download_button("Download scored CSV", out.to_csv(index=False), "scored.csv", "text/csv")
