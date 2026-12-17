"""Cleaning + feature engineering for the Shopzilla CSAT dataset.

The same `build_features` function is used for training and for the Streamlit app,
so there is no train/serve skew.
"""
import re
import numpy as np
import pandas as pd

RENAME = {
    "Unique id": "unique_id", "channel_name": "channel", "category": "category",
    "Sub-category": "sub_category", "Customer Remarks": "remarks", "Order_id": "order_id",
    "order_date_time": "order_dt", "Issue_reported at": "reported_at",
    "issue_responded": "responded_at", "Survey_response_Date": "survey_date",
    "Customer_City": "city", "Product_category": "product_category",
    "Item_price": "item_price", "connected_handling_time": "handling_time",
    "Agent_name": "agent", "Supervisor": "supervisor", "Manager": "manager",
    "Tenure Bucket": "tenure", "Agent Shift": "shift", "CSAT Score": "csat",
}

CAT_COLS = ["channel", "category", "sub_category", "product_category", "tenure",
            "shift", "supervisor", "manager", "agent", "city"]
NUM_COLS = ["log_response_min", "resp_negative", "resp_over_1h", "resp_over_1d",
            "hour_sin", "hour_cos", "dow", "day_of_month", "is_weekend",
            "has_order_info", "log_order_to_report_hrs", "has_price", "log_item_price"]
TEXT_NUM_COLS = ["has_remarks", "remarks_len", "remarks_words"]  # only for the text variant

DATE_FMT = "%d/%m/%Y %H:%M"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rename, drop exact duplicates, parse timestamps, fix typos, normalise text."""
    df = df.rename(columns=RENAME).copy()
    df = df.drop_duplicates(subset="unique_id").drop_duplicates()
    for c in ["reported_at", "responded_at", "order_dt"]:
        df[c] = pd.to_datetime(df[c], format=DATE_FMT, errors="coerce")
    df["survey_date"] = pd.to_datetime(df["survey_date"], format="%d-%b-%y", errors="coerce")
    for c in ["item_price", "handling_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["product_category"] = df["product_category"].replace({"Home Appliences": "Home Appliances"})
    for c in CAT_COLS:
        df[c] = df[c].astype("string").str.strip().fillna("Unknown")
    return df


def clean_text(s: pd.Series) -> pd.Series:
    """Remarks contain emojis that were exported as '?' - collapse them into a token."""
    s = s.fillna("").astype(str).str.lower()
    s = s.str.replace(r"\?{2,}", " emoji ", regex=True)
    s = s.str.replace(r"[^a-z0-9?!' ]", " ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def build_features(df: pd.DataFrame, rare_min: int = 1) -> pd.DataFrame:
    """Return model-ready frame (clean() must already have been applied)."""
    out = pd.DataFrame(index=df.index)
    for c in CAT_COLS:
        out[c] = df[c].astype(str)

    resp = (df["responded_at"] - df["reported_at"]).dt.total_seconds() / 60
    out["resp_negative"] = (resp < 0).astype(float)           # data-entry error: response before report
    resp = resp.clip(lower=0).fillna(0)
    out["log_response_min"] = np.log1p(resp)
    out["resp_over_1h"] = (resp > 60).astype(float)
    out["resp_over_1d"] = (resp > 1440).astype(float)

    h = df["reported_at"].dt.hour + df["reported_at"].dt.minute / 60
    out["hour_sin"] = np.sin(2 * np.pi * h / 24)
    out["hour_cos"] = np.cos(2 * np.pi * h / 24)
    out["dow"] = df["reported_at"].dt.dayofweek.astype(float)
    out["day_of_month"] = df["reported_at"].dt.day.astype(float)
    out["is_weekend"] = (out["dow"] >= 5).astype(float)

    o2r = (df["reported_at"] - df["order_dt"]).dt.total_seconds() / 3600
    out["has_order_info"] = o2r.notna().astype(float)
    out["log_order_to_report_hrs"] = np.log1p(o2r.clip(lower=0)).fillna(0)
    out["has_price"] = df["item_price"].notna().astype(float)
    out["log_item_price"] = np.log1p(df["item_price"].fillna(0))

    txt = clean_text(df["remarks"])
    out["remarks"] = txt
    out["has_remarks"] = (txt.str.len() > 0).astype(float)
    out["remarks_len"] = np.log1p(txt.str.len())
    out["remarks_words"] = np.log1p(txt.str.split().str.len().fillna(0))
    return out


def load_dataset(path: str):
    raw = pd.read_csv(path)
    df = clean(raw)
    X = build_features(df)
    y = df["csat"].astype(int).values - 1       # classes 0..4  <->  CSAT 1..5
    return raw, df, X, y
