"""Inference wrapper used by the CLI (predict.py) and the Streamlit app (app.py)."""
import json
import numpy as np
import pandas as pd
import keras

from .features import clean, build_features, DATE_FMT
from .model import to_inputs
from .evaluate import prior_correct, expected_score

RAW_COLS = ["Unique id", "channel_name", "category", "Sub-category", "Customer Remarks", "Order_id",
            "order_date_time", "Issue_reported at", "issue_responded", "Survey_response_Date",
            "Customer_City", "Product_category", "Item_price", "connected_handling_time",
            "Agent_name", "Supervisor", "Manager", "Tenure Bucket", "Agent Shift", "CSAT Score"]


class CSATPredictor:
    def __init__(self, art="artifacts"):
        self.meta = json.load(open(f"{art}/meta.json"))
        self.w = np.array(self.meta["class_weights"])
        self.models = {n: keras.saving.load_model(f"{art}/csat_{n}.keras", compile=False)
                       for n in ("ann", "ann_text")}

    # -- batch ---------------------------------------------------------------------------
    def predict_raw(self, raw: pd.DataFrame, use_text=False) -> pd.DataFrame:
        """raw: DataFrame in the original Shopzilla schema (CSAT Score column optional)."""
        raw = raw.copy()
        for c in RAW_COLS:
            if c not in raw:
                raw[c] = np.nan
        raw["Unique id"] = raw["Unique id"].fillna(pd.Series(range(len(raw)), index=raw.index).astype(str))
        df = clean(raw)
        X = build_features(df)
        name = "ann_text" if use_text else "ann"
        p = self.models[name].predict(to_inputs(X, use_text), batch_size=4096, verbose=0)
        cal = prior_correct(p, self.w)
        thr = self.meta["dissat_threshold"][name]
        out = pd.DataFrame(index=raw.index)
        out["expected_csat"] = expected_score(cal).round(3)
        out["p_dissatisfied"] = cal[:, :2].sum(1).round(4)               # calibrated P(CSAT<=2)
        out["risk_score"] = p[:, :2].sum(1).round(4)                      # balanced score used for flagging
        out["at_risk"] = out["risk_score"] >= thr
        for i in range(5):
            out[f"p_csat_{i+1}"] = cal[:, i].round(4)
        return out

    # -- single ticket -------------------------------------------------------------------
    def predict_ticket(self, channel, category, sub_category, product_category, tenure, shift,
                       supervisor, manager, agent, city, reported_at, responded_at,
                       order_dt=None, item_price=None, remarks=None, use_text=False):
        fmt = lambda d: pd.Timestamp(d).strftime(DATE_FMT) if d is not None else np.nan
        row = {"Unique id": "ticket", "channel_name": channel, "category": category,
               "Sub-category": sub_category, "Customer Remarks": remarks or np.nan, "Order_id": np.nan,
               "order_date_time": fmt(order_dt), "Issue_reported at": fmt(reported_at),
               "issue_responded": fmt(responded_at), "Survey_response_Date": "01-Aug-23",
               "Customer_City": city, "Product_category": product_category,
               "Item_price": item_price, "connected_handling_time": np.nan, "Agent_name": agent,
               "Supervisor": supervisor, "Manager": manager, "Tenure Bucket": tenure,
               "Agent Shift": shift, "CSAT Score": np.nan}
        return self.predict_raw(pd.DataFrame([row]), use_text=use_text).iloc[0]
