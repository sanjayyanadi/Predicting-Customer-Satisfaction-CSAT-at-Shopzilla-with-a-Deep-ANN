# Shopzilla CSAT Prediction with a Deep ANN

Predicts the 1-5 customer-satisfaction (CSAT) score of an e-commerce support interaction from
interaction metadata and, optionally, the customer's free-text remarks - and serves the model locally.

## Results (held-out test set, 12,887 tickets, seed 42)

| Model | Macro-F1 | QWK | AUC (dissatisfied) | RMSE* |
|---|---|---|---|---|
| Majority class | 0.164 | 0.000 | 0.500 | 1.379 |
| Gradient boosting (baseline) | 0.229 | 0.219 | 0.721 | 1.311 |
| **ANN - structured only** (real-time) | 0.230 | 0.257 | 0.730 | 1.308 |
| **ANN - structured + remarks** (post-survey) | 0.266 | 0.410 | 0.818 | 1.196 |

*RMSE of the expected score using prior-corrected (calibrated) probabilities. 5-fold CV of the structured ANN: AUC 0.712 ± 0.005.

**Honest summary**
* The target is 69% "5", so accuracy is a poor yardstick; we use QWK, macro-F1, RMSE and AUC for detecting CSAT <= 2.
* On structured data alone the ANN is *competitive with*, not far better than, gradient boosting. The signal is modest.
* The customer's remarks are the biggest lever (AUC 0.73 -> 0.82) but exist only after the survey (33% of rows).
* Response time is the dominant driver (CSAT ~4.4 at 5 min vs ~3.8 at one day, model-implied); agent identity and sub-category follow.
* An "ordinal-aware" loss gave **no measurable benefit** (ablation reported). Segment predictions are optimistic by ~0.05-0.1, and the model under-predicts the Email channel's problem (4.05 predicted vs 3.73 actual).

## Repository layout

```
data/        raw CSV
src/
  features.py   cleaning + feature engineering (shared by training and serving)
  model.py      multi-input ANN (embeddings + numeric + text branch), ordinal-aware loss
  evaluate.py   metrics, prior correction
  predict.py    CSATPredictor (inference wrapper)
train.py        staged training pipeline (main | ablation | cv | explain)
predict.py      batch scoring CLI
app.py          Streamlit local deployment
notebooks/CSAT_ANN.ipynb   full narrative: cleaning, EDA, features, architecture, evaluation, insight
artifacts/      trained models (.keras), metrics, metadata
figures/        saved plots
```

## Reproduce

```bash
pip install -r requirements.txt
python train.py --stage main       # ~2 min on CPU: split, baselines, both ANNs
python train.py --stage ablation   # ~2 min
python train.py --stage cv         # ~4 min
python train.py --stage explain    # ~20 s
jupyter nbconvert --to notebook --execute notebooks/CSAT_ANN.ipynb --inplace
```

## Run locally

```bash
streamlit run app.py                                              # UI: single ticket + CSV batch
python predict.py --csv new_tickets.csv --out scored.csv          # CLI (add --use-remarks for the text model)
```

## Design notes
* **Preprocessing inside the model** (StringLookup / Normalization / TextVectorization, fitted on train only) - no train/serve skew.
* **Leakage control:** survey date, order id and unique id are excluded. Negative response times (3.6%) are clipped and flagged, not dropped.
* **Class imbalance:** softened inverse-frequency weights, then **prior correction** at inference gives calibrated probabilities. "Balanced" output is used to flag at-risk customers; "calibrated" output for expected CSAT.
* **Flagging threshold** is tuned for F1 on validation data. For the real-time model it flags ~35% of tickets (64% recall, 27% precision); raise it for a smaller queue.

## Limitations
One month of data; random (not temporal) split; agent identity is predictive but should not drive individual performance decisions; validate on a later time window before relying on it.
