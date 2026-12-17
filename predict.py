"""Batch scoring CLI:  python predict.py --csv new_tickets.csv --out scored.csv [--use-remarks]

The CSV must follow the original Shopzilla schema (missing columns are tolerated)."""
import argparse
import pandas as pd
from src.predict import CSATPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", default="scored.csv")
ap.add_argument("--use-remarks", action="store_true",
                help="use the model that also reads Customer Remarks (post-survey scoring)")
a = ap.parse_args()

raw = pd.read_csv(a.csv)
scores = CSATPredictor().predict_raw(raw, use_text=a.use_remarks)
pd.concat([raw, scores], axis=1).to_csv(a.out, index=False)
print(f"Scored {len(raw):,} tickets -> {a.out}  |  flagged at-risk: {int(scores['at_risk'].sum()):,}")
